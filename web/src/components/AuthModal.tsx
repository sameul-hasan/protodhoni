"use client";

import { useEffect, useState } from "react";
import { X } from "lucide-react";
import type { AuthUser } from "@/lib/auth";
import { BANGLADESH_DISTRICTS } from "@/lib/constants";

interface AuthModalProps {
  open: boolean;
  initialMode?: "login" | "signup";
  onClose: () => void;
  onSuccess: (user: AuthUser) => void;
}

export function AuthModal({
  open,
  initialMode = "login",
  onClose,
  onSuccess,
}: AuthModalProps) {
  const [mode, setMode] = useState<"login" | "signup">(initialMode);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [username, setUsername] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [defaultDistrict, setDefaultDistrict] = useState("Dhaka");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setMode(initialMode);
    setError(null);
  }, [initialMode, open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const endpoint = mode === "login" ? "/api/auth/login" : "/api/auth/signup";
      const payload =
        mode === "login"
          ? { email, password }
          : { email, password, username, displayName, defaultDistrict };

      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Authentication failed.");
      }
      onSuccess(data.user as AuthUser);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink/40 p-4 backdrop-blur-[2px]"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="auth-dialog-title"
        className="w-full max-w-md rounded-xl border border-line bg-surface p-6 shadow-lg"
      >
        <div className="flex items-start justify-between gap-4 border-b border-line pb-4">
          <div>
            <h2 id="auth-dialog-title" className="font-display text-lg font-bold text-ink">
              {mode === "login" ? "Sign in to ProtoDhoni" : "Create Contributor Account"}
            </h2>
            <p className="mt-0.5 text-xs text-muted">
              Verified accounts track contributions and prevent duplicate leaderboard entries.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close dialog"
            className="rounded-lg p-1.5 text-muted transition hover:bg-canvas hover:text-ink"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Mode Switcher */}
        <div className="mt-4 grid grid-cols-2 rounded-lg border border-line bg-canvas p-1 text-xs font-semibold">
          <button
            type="button"
            onClick={() => {
              setMode("login");
              setError(null);
            }}
            className={`rounded-md py-1.5 transition ${
              mode === "login" ? "bg-surface text-ink shadow-sm" : "text-muted hover:text-ink"
            }`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("signup");
              setError(null);
            }}
            className={`rounded-md py-1.5 transition ${
              mode === "signup" ? "bg-surface text-ink shadow-sm" : "text-muted hover:text-ink"
            }`}
          >
            Create Account
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-3.5">
          {mode === "signup" && (
            <>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label htmlFor="auth-username" className="block text-xs font-medium text-ink">
                    Username *
                  </label>
                  <span className="mb-1 block text-[11px] text-muted">
                    3–24 chars (a-z, 0-9, _ or -)
                  </span>
                  <input
                    id="auth-username"
                    type="text"
                    required
                    pattern="^[a-zA-Z0-9_-]{3,24}$"
                    placeholder="sameul_dhk"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    className="field-input w-full rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink outline-none focus:border-accent"
                  />
                  <span className="field-error-msg mt-1 text-[11px] text-danger">
                    Use 3–24 letters, digits, _ or - (no spaces).
                  </span>
                </div>

                <div>
                  <label htmlFor="auth-display" className="block text-xs font-medium text-ink">
                    Display Name *
                  </label>
                  <span className="mb-1 block text-[11px] text-muted">2–40 chars</span>
                  <input
                    id="auth-display"
                    type="text"
                    required
                    minLength={2}
                    maxLength={40}
                    placeholder="Sameul Hasan"
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                    className="field-input w-full rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink outline-none focus:border-accent"
                  />
                  <span className="field-error-msg mt-1 text-[11px] text-danger">
                    Enter 2–40 characters.
                  </span>
                </div>
              </div>

              <div>
                <label htmlFor="auth-district" className="block text-xs font-medium text-ink">
                  Default Dialect / District
                </label>
                <select
                  id="auth-district"
                  value={defaultDistrict}
                  onChange={(e) => setDefaultDistrict(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink outline-none focus:border-accent"
                >
                  {BANGLADESH_DISTRICTS.map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              </div>
            </>
          )}

          <div>
            <label htmlFor="auth-email" className="block text-xs font-medium text-ink">
              Email *
            </label>
            <input
              id="auth-email"
              type="email"
              required
              autoComplete="email"
              placeholder="you@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="field-input mt-1 w-full rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink outline-none focus:border-accent"
            />
            <span className="field-error-msg mt-1 text-[11px] text-danger">
              Enter a valid email address.
            </span>
          </div>

          <div>
            <label htmlFor="auth-password" className="block text-xs font-medium text-ink">
              Password *
            </label>
            <span className="mb-1 block text-[11px] text-muted">Minimum 8 characters</span>
            <input
              id="auth-password"
              type="password"
              required
              minLength={8}
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              placeholder="••••••••"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="field-input w-full rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink outline-none focus:border-accent"
            />
            <span className="field-error-msg mt-1 text-[11px] text-danger">
              Password must be at least 8 characters.
            </span>
          </div>

          {error && (
            <p className="rounded-lg border border-danger/30 bg-danger-soft px-3 py-2 text-xs text-danger">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-accent px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-accent/90 disabled:opacity-50"
          >
            {loading
              ? "Please wait..."
              : mode === "login"
              ? "Sign In"
              : "Create Account"}
          </button>
        </form>
      </div>
    </div>
  );
}
