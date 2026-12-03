import { NextRequest, NextResponse } from "next/server";
import { loginUser, setSessionCookie } from "@/lib/auth";

export async function POST(req: NextRequest) {
  try {
    const body = (await req.json()) as Record<string, unknown>;
    const email = String(body.email ?? "").trim();
    const password = String(body.password ?? "");
    if (!email || !password) {
      return NextResponse.json({ error: "Email and password are required." }, { status: 400 });
    }

    const { user, token, authMode } = await loginUser({ email, password });
    const res = NextResponse.json({ user, authMode });
    setSessionCookie(res, token, req);
    return res;
  } catch (err) {
    const message = err instanceof Error ? err.message : "Invalid email or password.";
    return NextResponse.json({ error: message }, { status: 401 });
  }
}
