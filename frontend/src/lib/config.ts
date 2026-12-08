/**
 * Centralized frontend API configuration for local & Docker Compose execution.
 */
const rawBase = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "";
export const API_BASE_URL = rawBase.replace(/\/+$/, "");
