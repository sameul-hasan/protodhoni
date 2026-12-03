"use client";

import { BookOpen, LogIn, LogOut, Mic, Trophy } from "lucide-react";
import type { AuthUser } from "@/lib/auth";
import type { AppTab } from "@/lib/constants";

interface NavbarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  user: AuthUser | null;
  onOpenAuth: (mode: "login" | "signup") => void;
  onLogout: () => void;
}

const TABS: { id: AppTab; label: string; mobileLabel: string; icon: typeof Mic }[] = [
  { id: "test", label: "Test & Contribute", mobileLabel: "Test", icon: Mic },
  { id: "leaderboard", label: "Leaderboard", mobileLabel: "Leaderboard", icon: Trophy },
  { id: "research", label: "Model & Paper", mobileLabel: "Paper", icon: BookOpen },
];

export function Navbar({
  activeTab,
  onSelectTab,
  user,
  onOpenAuth,
  onLogout,
}: NavbarProps) {
  return (
    <>
      <header className="sticky top-0 z-30 border-b border-line bg-surface/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
          <button
            type="button"
            onClick={() => onSelectTab("test")}
            className="flex min-h-[40px] items-center gap-2.5 text-left"
          >
            <img
              src="/logo.png"
              alt="ProtoDhoni logo"
              className="h-8 w-8 shrink-0 rounded-lg border border-line object-cover"
            />
            <div className="flex items-baseline gap-2">
              <span className="font-display text-base font-bold tracking-tight text-ink">
                ProtoDhoni
              </span>
              <span className="font-bangla text-xs font-semibold text-accent">
                প্রোটোধ্বনি
              </span>
            </div>
          </button>

          {/* Desktop 3-tab navigation */}
          <nav aria-label="Primary navigation" className="hidden items-center gap-1 md:flex">
            {TABS.map((t) => {
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  aria-current={active ? "page" : undefined}
                  onClick={() => onSelectTab(t.id)}
                  className={`rounded-lg px-3 py-1.5 text-sm font-semibold transition ${
                    active
                      ? "bg-canvas text-ink ring-1 ring-line"
                      : "text-muted hover:text-ink"
                  }`}
                >
                  {t.label}
                </button>
              );
            })}
          </nav>

          {/* Auth Controls */}
          <div className="flex shrink-0 items-center gap-2">
            {user ? (
              <div className="flex items-center gap-1.5">
                <span className="max-w-[120px] truncate rounded-lg border border-line bg-canvas px-2.5 py-1.5 font-mono text-xs font-medium text-ink sm:max-w-[180px]">
                  @{user.username}
                </span>
                <button
                  type="button"
                  onClick={onLogout}
                  aria-label="Sign out"
                  title="Sign out"
                  className="inline-flex min-h-[40px] items-center gap-1 rounded-lg border border-line bg-surface px-2.5 py-1.5 text-xs font-medium text-muted transition hover:border-ink hover:text-ink"
                >
                  <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                  <span className="hidden sm:inline">Sign out</span>
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => onOpenAuth("login")}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-semibold text-ink transition hover:border-accent hover:text-accent"
              >
                <LogIn className="h-3.5 w-3.5" aria-hidden="true" />
                Sign in
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Mobile Bottom Tab Bar */}
      <nav
        aria-label="Mobile navigation"
        className="mobile-bottom-nav fixed inset-x-0 bottom-0 z-30 border-t border-line bg-surface/95 backdrop-blur-md md:hidden"
      >
        <div className="grid grid-cols-3 gap-1 px-1 pt-1">
          {TABS.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => onSelectTab(t.id)}
                className={`relative flex min-h-[52px] flex-col items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-semibold transition ${
                  active ? "bg-accent-soft/70 text-accent" : "text-muted hover:text-ink"
                }`}
              >
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-4 top-0 h-0.5 rounded-full bg-accent"
                  />
                )}
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span>{t.mobileLabel}</span>
              </button>
            );
          })}
        </div>
      </nav>
    </>
  );
}
