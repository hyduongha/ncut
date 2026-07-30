import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from datetime import datetime
import argparse
import os
import re
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse import coo_matrix
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from skimage import color, io


# ============================================================
# Utilities for eigenvectors
# ============================================================
def _normalize(v: np.ndarray, eps: float = 1e-12):
    v = np.asarray(v, dtype=complex)
    norm = np.linalg.norm(v)
    if norm < eps:
        return v, 0.0
    return v / norm, float(norm)


def _canonicalize_phase(v: np.ndarray) -> np.ndarray:
    """Fix the global phase using the largest-magnitude component."""
    v = np.asarray(v, dtype=complex)
    v, norm = _normalize(v)
    if norm == 0:
        return v

    idx = int(np.argmax(np.abs(v)))
    phase = np.angle(v[idx])
    return v * np.exp(-1j * phase)


def _vector_to_real(v: np.ndarray) -> np.ndarray:
    """
    Rotate a complex vector by a global phase to maximize its real part,
    then return a normalized real vector for KMeans.
    """
    v = np.asarray(v, dtype=complex)
    v, norm = _normalize(v)
    if norm == 0:
        return np.real(v)

    real_part = np.real(v)
    imag_part = np.imag(v)

    aa = float(real_part @ real_part)
    bb = float(imag_part @ imag_part)
    ab = float(real_part @ imag_part)

    theta = 0.5 * np.arctan2(2.0 * ab, aa - bb)
    v_rotated = v * np.exp(-1j * theta)

    v_real = np.real(v_rotated)
    real_norm = np.linalg.norm(v_real)
    if real_norm < 1e-15:
        return v_real
    return v_real / real_norm


def _realify_columns(V: np.ndarray) -> np.ndarray:
    """Convert eigenvector columns to normalized real vectors."""
    V = np.asarray(V, dtype=complex)
    if V.ndim != 2 or V.shape[1] == 0:
        rows = V.shape[0] if V.ndim == 2 else 0
        return np.zeros((rows, 0), dtype=np.float32)

    columns = []
    for i in range(V.shape[1]):
        v = _canonicalize_phase(V[:, i])
        columns.append(_vector_to_real(v).astype(np.float32))
    return np.column_stack(columns)


def _select_nontrivial_by_degree(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    degree_values: np.ndarray,
    k: int,
):
    """
    Remove the trivial normalized-Laplacian vector, approximately sqrt(D),
    then select the k smallest remaining Ritz eigenpairs.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    eigenvectors = np.asarray(eigenvectors, dtype=complex)
    degree_values = np.asarray(degree_values, dtype=float)

    if eigenvectors.ndim != 2 or eigenvectors.shape[1] == 0:
        return (
            np.array([], dtype=float),
            np.zeros((eigenvectors.shape[0], 0), dtype=complex),
        )

    trivial = np.sqrt(np.maximum(degree_values, 0.0))
    trivial /= max(np.linalg.norm(trivial), 1e-12)
    trivial = trivial.astype(complex)

    overlaps = []
    for i in range(eigenvectors.shape[1]):
        v = _canonicalize_phase(eigenvectors[:, i])
        v, _ = _normalize(v)
        overlaps.append(float(abs(np.vdot(v, trivial))))

    trivial_idx = int(np.argmax(overlaps))

    keep = [i for i in range(eigenvectors.shape[1]) if i != trivial_idx]
    keep = sorted(keep, key=lambda i: eigenvalues[i])[:k]

    return eigenvalues[keep], eigenvectors[:, keep]


# ============================================================
# Common Normalized-Cut preprocessing
# ============================================================
def compute_weight_matrix_coo_knn(
    image: np.ndarray,
    sigma_i: float,
    sigma_x: float,
    k_neighbors: int = 30,
) -> coo_matrix:
    """
    Build the same sparse KNN affinity matrix W used by the four-method code.
    """
    h, w, c = image.shape
    n_pixels = h * w

    if n_pixels < 2:
        raise ValueError("The image must contain at least two pixels.")

    # Avoid NearestNeighbors errors when an image has fewer than 30 pixels.
    k_neighbors = max(1, min(int(k_neighbors), n_pixels))

    coords = np.array(np.meshgrid(range(h), range(w))).reshape(2, -1).T
    features = image.reshape(-1, c)

    knn = NearestNeighbors(n_neighbors=k_neighbors, algorithm="ball_tree")
    knn.fit(coords)
    distances, indices = knn.kneighbors(coords)

    row_idx = np.repeat(np.arange(n_pixels), k_neighbors)
    col_idx = indices.reshape(-1)

    feature_diff = features[row_idx] - features[col_idx]
    feature_weight = np.exp(
        -np.sum(feature_diff ** 2, axis=1) / (2.0 * sigma_i ** 2)
    )
    spatial_weight = np.exp(
        -(distances.reshape(-1) ** 2) / (2.0 * sigma_x ** 2)
    )

    values = feature_weight * spatial_weight
    return sp.coo_matrix(
        (values, (row_idx, col_idx)),
        shape=(n_pixels, n_pixels),
    )


def build_ncut_matrix(W_coo: coo_matrix):
    """
    Build the symmetric normalized Laplacian:
        A = I - D^(-1/2) W D^(-1/2)
    """
    if not isinstance(W_coo, coo_matrix):
        W_coo = W_coo.tocoo()

    W_sym = (W_coo + W_coo.T).tocoo()
    W_sym.data *= 0.5

    degree_values = np.asarray(W_sym.sum(axis=1)).reshape(-1)
    degree_inv_sqrt = 1.0 / np.sqrt(degree_values + 1e-8)

    row, col = W_sym.row, W_sym.col
    normalized_data = (
        W_sym.data * degree_inv_sqrt[row] * degree_inv_sqrt[col]
    )
    W_normalized = coo_matrix(
        (normalized_data, (row, col)),
        shape=W_sym.shape,
    ).toarray()

    A = np.eye(W_coo.shape[0], dtype=float) - W_normalized
    A = 0.5 * (A + A.T)
    return A, degree_values


# ============================================================
# Classical Lanczos eigensolver for method L
# ============================================================
def compute_ncut_lanczos_cpu(
    A: np.ndarray,
    degree_values: np.ndarray,
    k: int,
    *,
    max_iter: int = 1000,
    tol: float = 1e-10,
    seed: int = 123,
    krylov_dim: int = 48,
):
    """
    Find the k smallest non-trivial eigenpairs of normalized Laplacian A
    with classical Lanczos and full re-orthogonalization.

    Flow:
      1. Build a Krylov basis Q by the three-term Lanczos recurrence.
      2. Form the small tridiagonal matrix T = Q.T @ A @ Q.
      3. Solve the eigenproblem of T only.
      4. Reconstruct Ritz vectors in the original space: V = Q @ Z.
      5. Remove the trivial vector approximately sqrt(D).
      6. Return k real eigenvectors for spectral clustering.
    """
    A = np.asarray(A, dtype=float)
    degree_values = np.asarray(degree_values, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")
    if not np.allclose(A, A.T, atol=1e-10):
        raise ValueError("A must be symmetric for Lanczos.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    n = A.shape[0]
    if n < k + 1:
        raise ValueError(
            f"The matrix dimension n={n} is too small for k={k} "
            "after removing the trivial eigenvector."
        )

    # At least k+1 Ritz vectors are needed because one trivial vector is removed.
    max_steps = min(
        int(max_iter),
        n,
        max(int(krylov_dim), k + 2),
    )

    rng = np.random.default_rng(seed)
    q = rng.normal(size=n).astype(np.float64)
    q /= max(np.linalg.norm(q), 1e-15)

    Q = [q]
    alphas = []
    betas = []

    q_prev = np.zeros(n, dtype=np.float64)
    beta_prev = 0.0

    for _ in range(max_steps):
        q_cur = Q[-1]
        z = A @ q_cur

        alpha = float(np.dot(q_cur, z))
        alphas.append(alpha)

        # Three-term Lanczos recurrence.
        z = z - alpha * q_cur - beta_prev * q_prev

        # Full re-orthogonalization for numerical stability.
        for q_i in Q:
            z = z - float(np.dot(q_i, z)) * q_i

        beta_new = float(np.linalg.norm(z))
        if beta_new < tol or len(alphas) >= max_steps:
            break

        betas.append(beta_new)
        q_prev = q_cur
        beta_prev = beta_new
        Q.append(z / beta_new)

    m = len(alphas)
    if m < k + 1:
        raise RuntimeError(
            f"Lanczos generated only m={m} basis vectors; at least "
            f"k+1={k + 1} are required. Increase --krylov-dim or reduce --tol."
        )

    # Small tridiagonal projected matrix.
    T = np.zeros((m, m), dtype=np.float64)
    T[np.arange(m), np.arange(m)] = np.asarray(alphas)

    if m > 1:
        offdiag = np.asarray(betas[: m - 1], dtype=np.float64)
        T[np.arange(m - 1), np.arange(1, m)] = offdiag
        T[np.arange(1, m), np.arange(m - 1)] = offdiag

    # This is eigh(T), not eigh(A). T is only m x m.
    ritz_values, Z = np.linalg.eigh(T)
    order = np.argsort(np.real(ritz_values))
    ritz_values = np.real(ritz_values[order])
    Z = Z[:, order]

    Q_mat = np.column_stack(Q[:m])
    all_ritz_vectors = Q_mat @ Z

    # Keep a small low-eigenvalue candidate pool before removing the trivial vector.
    n_candidates = min(m, max(2 * k + 4, k + 2))
    candidate_values = ritz_values[:n_candidates]
    candidate_vectors = all_ritz_vectors[:, :n_candidates].astype(complex)

    for i in range(candidate_vectors.shape[1]):
        candidate_vectors[:, i] = _canonicalize_phase(candidate_vectors[:, i])
        candidate_vectors[:, i], _ = _normalize(candidate_vectors[:, i])

    eigenvalues, eigenvectors_complex = _select_nontrivial_by_degree(
        eigenvalues=candidate_values,
        eigenvectors=candidate_vectors,
        degree_values=degree_values,
        k=k,
    )

    if eigenvectors_complex.shape[1] < k:
        raise RuntimeError(
            f"Lanczos returned only {eigenvectors_complex.shape[1]} "
            f"non-trivial vectors; expected {k}."
        )

    # Recompute eigenvalues by Rayleigh quotients on A.
    eigenvalues = np.array(
        [
            float(
                np.real(
                    np.vdot(
                        eigenvectors_complex[:, i],
                        A @ eigenvectors_complex[:, i],
                    )
                )
            )
            for i in range(eigenvectors_complex.shape[1])
        ],
        dtype=float,
    )

    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors_complex = eigenvectors_complex[:, order]

    eigenvectors_real = _realify_columns(eigenvectors_complex)
    return eigenvalues, eigenvectors_real


# ============================================================
# Spectral clustering and output
# ============================================================
def row_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def assign_labels(eigenvectors: np.ndarray, k: int) -> np.ndarray:
    return KMeans(
        n_clusters=k,
        random_state=0,
        n_init=20,
    ).fit(eigenvectors).labels_


def save_seg_file(
    labels: np.ndarray,
    image_shape,
    output_path: str,
    image_name: str = "image",
):
    h, w = image_shape[:2]
    labels = np.asarray(labels).reshape(h, w)
    segments = len(np.unique(labels))

    header = [
        "format ascii cr",
        f"date {datetime.now().strftime('%a %b %d %H:%M:%S %Y')}",
        f"image {image_name}",
        "user 1102",
        f"width {w}",
        f"height {h}",
        f"segments {segments}",
        "gray 0",
        "invert 0",
        "flipflop 0",
        "data",
    ]

    data_lines = []
    for row in range(h):
        row_labels = labels[row]
        start_col = 0
        current_label = row_labels[0]

        for col in range(1, w):
            if row_labels[col] != current_label:
                data_lines.append(
                    f"{current_label} {row} {start_col} {col}"
                )
                start_col = col
                current_label = row_labels[col]

        data_lines.append(f"{current_label} {row} {start_col} {w}")

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(header) + "\n")
        file.write("\n".join(data_lines) + "\n")

    print(f"✅ File SEG đã lưu: {output_path}")


def normalized_cuts_lanczos(
    image_name: str,
    image_path: str,
    output_path: str,
    k: int,
    sigma_i: float,
    sigma_x: float,
    *,
    k_neighbors: int = 30,
    max_iter: int = 1000,
    tol: float = 1e-10,
    seed: int = 123,
    krylov_dim: int = 48,
):
    """Run the complete standalone L-method segmentation pipeline."""
    image = io.imread(image_path)

    if image.ndim == 2:
        image = color.gray2rgb(image)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    image = image.astype(np.float64)
    if image.max() > 1.0:
        image /= 255.0

    # 1. Build W.
    start_total = time.perf_counter()
    W_coo = compute_weight_matrix_coo_knn(
        image=image,
        sigma_i=sigma_i,
        sigma_x=sigma_x,
        k_neighbors=k_neighbors,
    )

    # 2. Build the normalized Laplacian A.
    A, degree_values = build_ncut_matrix(W_coo)

    # 3. Find the k smallest non-trivial Lanczos eigenvectors.
    start_lanczos = time.perf_counter()
    eigenvalues, eigenvectors = compute_ncut_lanczos_cpu(
        A=A,
        degree_values=degree_values,
        k=k,
        max_iter=max_iter,
        tol=tol,
        seed=seed,
        krylov_dim=krylov_dim,
    )
    end_lanczos = time.perf_counter()

    # 4. Row-normalize the spectral embedding.
    embedding = row_normalize(eigenvectors)

    # 5. Segment with the same KMeans configuration as the four-method code.
    labels = assign_labels(embedding, k)

    # 6. Save the result with the same _L.seg suffix.
    seg_path = output_path + "_L.seg"
    save_seg_file(
        labels=labels.reshape(image.shape[:2]),
        image_shape=image.shape,
        output_path=seg_path,
        image_name=image_name,
    )

    end_total = time.perf_counter()

    print("Eigenvalues L:", eigenvalues)
    print(f"Lanczos time: {end_lanczos - start_lanczos:.6f} seconds")
    print(f"Total L pipeline time: {end_total - start_total:.6f} seconds")

    del W_coo, A
    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "labels": labels,
        "seg_path": seg_path,
        "lanczos_seconds": end_lanczos - start_lanczos,
        "total_seconds": end_total - start_total,
    }


# ============================================================
# Read images directly from one folder and save results there
# ============================================================
def _extract_k_from_filename(file_name: str) -> int:
    """
    Extract the number of clusters k from the end of the image filename.

    Examples:
        image_4.png -> k = 4
        sample_3.jpg -> k = 3
    """
    match = re.search(
        r"_(\d+)\.(?:png|jpg|jpeg|bmp|gif)$",
        file_name,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError(
            "Cannot determine k from the image filename. "
            "The filename must end like '_4.png' or '_3.jpg': "
            f"{file_name}"
        )
    return int(match.group(1))


def main(
    data_dir: str,
    *,
    sigma_i: float,
    sigma_x: float,
    k_neighbors: int,
    krylov_dim: int,
    max_iter: int,
    tol: float,
    seed: int,
):
    """
    Read all supported images directly from data_dir and save each result
    back to the same directory with the suffix _L.seg.
    """
    data_dir = os.path.abspath(data_dir)

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data folder does not exist: {data_dir}")

    image_files = sorted(
        file_name
        for file_name in os.listdir(data_dir)
        if file_name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif"))
    )

    if not image_files:
        raise FileNotFoundError(f"No image files found in: {data_dir}")

    print(f"Input and output folder: {data_dir}")
    print(f"Number of images found: {len(image_files)}")

    processed = 0
    skipped = 0

    for idx, file_name in enumerate(image_files, start=1):
        try:
            k = _extract_k_from_filename(file_name)
        except ValueError as error:
            # Skip unrelated images whose names do not contain the cluster count.
            print(f"⚠️ Skip image {file_name}: {error}")
            skipped += 1
            continue

        image_path = os.path.join(data_dir, file_name)

        # Save directly in the same folder:
        # abc_4.png -> abc_4_L.seg
        save_name = os.path.join(
            data_dir,
            os.path.splitext(file_name)[0],
        )

        print("=" * 72)
        print(f"📷 Processing image {idx}/{len(image_files)}: {image_path}")
        print(f"k={k}, sigma_i={sigma_i}, sigma_x={sigma_x}")

        normalized_cuts_lanczos(
            image_name=file_name,
            image_path=image_path,
            output_path=save_name,
            k=k,
            sigma_i=sigma_i,
            sigma_x=sigma_x,
            k_neighbors=k_neighbors,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
            krylov_dim=krylov_dim,
        )
        processed += 1

    print("=" * 72)
    print(f"✅ Completed. Processed: {processed}; skipped: {skipped}")
    print(f"Results were saved directly in: {data_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run method L only: classical Lanczos + spectral embedding "
            "+ KMeans. Images are read from one folder and _L.seg files "
            "are saved into the same folder."
        )
    )
    parser.add_argument(
        "data_dir",
        type=str,
        help=(
            "Input/output folder. You may provide either a full path, for example "
            "'/content/drive/MyDrive/MyShortcut', or only a folder/shortcut name "
            "inside MyDrive, for example 'MyShortcut'."
        ),
    )
    parser.add_argument("--sigma-i", type=float, default=0.009)
    parser.add_argument("--sigma-x", type=float, default=8.0)
    parser.add_argument("--k-neighbors", type=int, default=30)
    parser.add_argument("--krylov-dim", type=int, default=48)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--seed", type=int, default=123)

    args = parser.parse_args()

    # Accept either a full path or a folder/shortcut name inside MyDrive.
    if os.path.isabs(args.data_dir):
        resolved_data_dir = args.data_dir
    else:
        resolved_data_dir = os.path.join("/content/drive/MyDrive", args.data_dir)

    main(
        data_dir=resolved_data_dir,
        sigma_i=args.sigma_i,
        sigma_x=args.sigma_x,
        k_neighbors=args.k_neighbors,
        krylov_dim=args.krylov_dim,
        max_iter=args.max_iter,
        tol=args.tol,
        seed=args.seed,
    )
