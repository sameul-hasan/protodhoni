import { NextRequest, NextResponse } from "next/server";
import { getAuthMode, getSessionUser } from "@/lib/auth";

export const dynamic = "force-dynamic";

export async function GET(req: NextRequest) {
  try {
    const user = await getSessionUser(req);
    return NextResponse.json({ user, authMode: getAuthMode() });
  } catch {
    return NextResponse.json({ user: null, authMode: getAuthMode() });
  }
}
