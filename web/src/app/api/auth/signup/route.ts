import { NextRequest, NextResponse } from "next/server";
import { setSessionCookie, signUpUser, validateSignUpFields } from "@/lib/auth";

export async function POST(req: NextRequest) {
  try {
    const body = (await req.json()) as Record<string, unknown>;
    const email = String(body.email ?? "").trim();
    const password = String(body.password ?? "");
    const username = String(body.username ?? "").trim();
    const displayName = String(body.displayName ?? "").trim();
    const defaultDistrict = String(body.defaultDistrict ?? "Dhaka").trim();

    const validationErr = validateSignUpFields({
      email,
      password,
      username,
      displayName,
      defaultDistrict,
    });
    if (validationErr) {
      return NextResponse.json({ error: validationErr }, { status: 400 });
    }

    const { user, token, authMode } = await signUpUser({
      email,
      password,
      username,
      displayName,
      defaultDistrict,
    });
    const res = NextResponse.json({ user, authMode });
    setSessionCookie(res, token, req);
    return res;
  } catch (err) {
    const message = err instanceof Error ? err.message : "Could not create account.";
    const status = message.includes("taken") || message.includes("already") ? 409 : 400;
    return NextResponse.json({ error: message }, { status });
  }
}
