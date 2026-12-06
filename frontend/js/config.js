/**
 * Summeriz Frontend Runtime Configuration
 *
 * Deployment modes:
 * 1. Unified mode (FastAPI serves frontend at `/`): leave `API_BASE_URL` as `""`.
 * 2. Split mode (e.g., GitHub Pages frontend + remote FastAPI backend):
 *    Set `API_BASE_URL` to your deployed backend origin without a trailing slash,
 *    e.g., `"https://api.yourdomain.com"` or `"https://your-space.hf.space"`.
 */
window.SUMMERIZ_CONFIG = Object.assign(
  {
    API_BASE_URL: "",
    REQUEST_TIMEOUT_MS: 60000,
  },
  window.SUMMERIZ_CONFIG || {}
);
