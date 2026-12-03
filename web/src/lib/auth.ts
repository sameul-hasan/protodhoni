import {
  createHmac,
  randomBytes,
  randomUUID,
  scryptSync,
  timingSafeEqual,
} from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { NextRequest, NextResponse } from "next/server";
import { createClient, type SupabaseClient } from "@supabase/supabase-js";

export const COOKIE_NAME = "protodhoni_session";
export const USERNAME_REGEX = /^[a-zA-Z0-9_-]{3,24}$/;
const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const COOKIE_MAX_AGE = 60 * 60 * 24 * 7; // 7 days

export interface AuthUser {
  id: string;
  email: string;
  username: string;
  displayName: string;
  defaultDistrict: string;
}

interface LocalUserRecord extends AuthUser {
  passwordHash: string;
  createdAt: string;
}

const LOCAL_DIR = join(process.cwd(), ".local_data");
const LOCAL_USERS_JSON = join(LOCAL_DIR, "users.json");

const globalAuthState = globalThis as unknown as {
  __protodhoniUsersMemory?: LocalUserRecord[];
};
if (!globalAuthState.__protodhoniUsersMemory) {
  globalAuthState.__protodhoniUsersMemory = [];
}

function getSupabaseAdmin(): SupabaseClient | null {
  const url = process.env.SUPABASE_URL;
  const key = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!url || !key) return null;
  return createClient(url, key, {
    auth: { persistSession: false, autoRefreshToken: false },
  });
}

export function getAuthMode(): "supabase" | "local" {
  return getSupabaseAdmin() ? "supabase" : "local";
}

function getLocalSecret(): string {
  return process.env.SESSION_SECRET || "protodhoni-local-dev-secret";
}

function hashPassword(password: string): string {
  const salt = randomBytes(16).toString("hex");
  const derived = scryptSync(password, salt, 64).toString("hex");
  return `${salt}:${derived}`;
}

function verifyPassword(password: string, stored: string): boolean {
  const parts = stored.split(":");
  if (parts.length !== 2) return false;
  const [salt, expectedHex] = parts;
  const expectedBuf = Buffer.from(expectedHex, "hex");
  const actualBuf = scryptSync(password, salt, 64);
  if (expectedBuf.length !== actualBuf.length) return false;
  return timingSafeEqual(expectedBuf, actualBuf);
}

function signLocalToken(userId: string): string {
  const payload = Buffer.from(
    JSON.stringify({ id: userId, exp: Date.now() + COOKIE_MAX_AGE * 1000 }),
    "utf-8"
  ).toString("base64url");
  const sig = createHmac("sha256", getLocalSecret()).update(payload).digest("base64url");
  return `${payload}.${sig}`;
}

function verifyLocalToken(token: string): string | null {
  const parts = token.split(".");
  if (parts.length !== 2) return null;
  const [payloadB64, sigB64] = parts;
  const expectedSig = createHmac("sha256", getLocalSecret()).update(payloadB64).digest();
  const actualSig = Buffer.from(sigB64, "base64url");
  if (expectedSig.length !== actualSig.length || !timingSafeEqual(expectedSig, actualSig)) {
    return null;
  }
  try {
    const parsed = JSON.parse(Buffer.from(payloadB64, "base64url").toString("utf-8")) as {
      id?: string;
      exp?: number;
    };
    if (!parsed.id || !parsed.exp || parsed.exp < Date.now()) return null;
    return parsed.id;
  } catch {
    return null;
  }
}

function readLocalUsers(): LocalUserRecord[] {
  try {
    if (!existsSync(LOCAL_USERS_JSON)) {
      return globalAuthState.__protodhoniUsersMemory ?? [];
    }
    const raw = readFileSync(LOCAL_USERS_JSON, "utf-8");
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as LocalUserRecord[]) : [];
  } catch {
    return globalAuthState.__protodhoniUsersMemory ?? [];
  }
}

function writeLocalUsers(users: LocalUserRecord[]): void {
  globalAuthState.__protodhoniUsersMemory = users;
  try {
    mkdirSync(LOCAL_DIR, { recursive: true });
    writeFileSync(LOCAL_USERS_JSON, JSON.stringify(users, null, 2) + "\n", "utf-8");
  } catch {
    // Ephemeral fallback on read-only serverless environment
  }
}

function sanitizeUser(u: LocalUserRecord): AuthUser {
  return {
    id: u.id,
    email: u.email,
    username: u.username,
    displayName: u.displayName,
    defaultDistrict: u.defaultDistrict,
  };
}

export function validateSignUpFields(input: {
  email: string;
  password: string;
  username: string;
  displayName: string;
  defaultDistrict: string;
}): string | null {
  if (!EMAIL_REGEX.test(input.email)) return "Please enter a valid email address.";
  if (input.password.length < 8 || input.password.length > 128) {
    return "Password must be between 8 and 128 characters.";
  }
  if (!USERNAME_REGEX.test(input.username)) {
    return "Username must be 3–24 chars (letters, digits, _ or -).";
  }
  if (input.displayName.length < 2 || input.displayName.length > 40) {
    return "Display name must be 2–40 characters.";
  }
  if (!input.defaultDistrict) return "Please select a district.";
  return null;
}

export async function signUpUser(input: {
  email: string;
  password: string;
  username: string;
  displayName: string;
  defaultDistrict: string;
}): Promise<{ user: AuthUser; token: string; authMode: "supabase" | "local" }> {
  const email = input.email.trim().toLowerCase();
  const username = input.username.trim();
  const displayName = input.displayName.trim();
  const defaultDistrict = input.defaultDistrict.trim().slice(0, 48) || "Dhaka";

  const supabase = getSupabaseAdmin();
  if (supabase) {
    // Check username availability first
    const { data: existingProfile } = await supabase
      .from("profiles")
      .select("id")
      .ilike("username", username)
      .maybeSingle();
    if (existingProfile) {
      throw new Error("This username is already taken.");
    }

    const { data: created, error: createErr } = await supabase.auth.admin.createUser({
      email,
      password: input.password,
      email_confirm: true,
    });
    if (createErr || !created.user) {
      throw new Error(createErr?.message || "Failed to create account.");
    }

    const userId = created.user.id;
    const { error: profErr } = await supabase.from("profiles").insert({
      id: userId,
      username,
      display_name: displayName,
      default_district: defaultDistrict,
    });
    if (profErr) {
      await supabase.auth.admin.deleteUser(userId).catch(() => {});
      throw new Error(
        profErr.message.includes("unique")
          ? "This username is already taken."
          : `Profile creation failed: ${profErr.message}`
      );
    }

    const { data: signInData, error: signInErr } = await supabase.auth.signInWithPassword({
      email,
      password: input.password,
    });
    if (signInErr || !signInData.session) {
      throw new Error(signInErr?.message || "Account created, please sign in.");
    }

    return {
      user: { id: userId, email, username, displayName, defaultDistrict },
      token: signInData.session.access_token,
      authMode: "supabase",
    };
  }

  // Local mode
  const users = readLocalUsers();
  if (users.some((u) => u.email.toLowerCase() === email)) {
    throw new Error("An account with this email already exists.");
  }
  if (users.some((u) => u.username.toLowerCase() === username.toLowerCase())) {
    throw new Error("This username is already taken.");
  }
  const newUser: LocalUserRecord = {
    id: randomUUID(),
    email,
    username,
    displayName,
    defaultDistrict,
    passwordHash: hashPassword(input.password),
    createdAt: new Date().toISOString(),
  };
  users.push(newUser);
  writeLocalUsers(users);
  return {
    user: sanitizeUser(newUser),
    token: signLocalToken(newUser.id),
    authMode: "local",
  };
}

export async function loginUser(input: {
  email: string;
  password: string;
}): Promise<{ user: AuthUser; token: string; authMode: "supabase" | "local" }> {
  const email = input.email.trim().toLowerCase();
  const supabase = getSupabaseAdmin();
  if (supabase) {
    const { data, error } = await supabase.auth.signInWithPassword({
      email,
      password: input.password,
    });
    if (error || !data.session || !data.user) {
      throw new Error("Invalid email or password.");
    }
    const { data: profile, error: profErr } = await supabase
      .from("profiles")
      .select("id, username, display_name, default_district")
      .eq("id", data.user.id)
      .single();
    if (profErr || !profile) {
      throw new Error("Contributor profile not found.");
    }
    return {
      user: {
        id: profile.id,
        email: data.user.email || email,
        username: profile.username,
        displayName: profile.display_name,
        defaultDistrict: profile.default_district,
      },
      token: data.session.access_token,
      authMode: "supabase",
    };
  }

  const users = readLocalUsers();
  const found = users.find((u) => u.email.toLowerCase() === email);
  if (!found || !verifyPassword(input.password, found.passwordHash)) {
    throw new Error("Invalid email or password.");
  }
  return {
    user: sanitizeUser(found),
    token: signLocalToken(found.id),
    authMode: "local",
  };
}

export async function getSessionUser(req: NextRequest): Promise<AuthUser | null> {
  const token = req.cookies.get(COOKIE_NAME)?.value;
  if (!token) return null;

  const supabase = getSupabaseAdmin();
  if (supabase) {
    const { data, error } = await supabase.auth.getUser(token);
    if (error || !data.user) return null;
    const { data: profile } = await supabase
      .from("profiles")
      .select("id, username, display_name, default_district")
      .eq("id", data.user.id)
      .maybeSingle();
    if (!profile) return null;
    return {
      id: profile.id,
      email: data.user.email || "",
      username: profile.username,
      displayName: profile.display_name,
      defaultDistrict: profile.default_district,
    };
  }

  const userId = verifyLocalToken(token);
  if (!userId) return null;
  const found = readLocalUsers().find((u) => u.id === userId);
  return found ? sanitizeUser(found) : null;
}

function isHttpsRequest(req?: NextRequest): boolean {
  if (!req) return process.env.NODE_ENV === "production";
  const proto = req.headers.get("x-forwarded-proto") || req.nextUrl.protocol.replace(":", "");
  return proto === "https";
}

export function setSessionCookie(res: NextResponse, token: string, req?: NextRequest): void {
  res.cookies.set(COOKIE_NAME, token, {
    httpOnly: true,
    sameSite: "lax",
    path: "/",
    secure: isHttpsRequest(req),
    maxAge: COOKIE_MAX_AGE,
  });
}

export function clearSessionCookie(res: NextResponse, req?: NextRequest): void {
  res.cookies.set(COOKIE_NAME, "", {
    httpOnly: true,
    sameSite: "lax",
    path: "/",
    secure: isHttpsRequest(req),
    maxAge: 0,
  });
}
