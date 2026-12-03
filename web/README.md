# ProtoDhoni Web Lab (`web/`)

Clean, architectural **React + Next.js + Tailwind CSS + In-Browser ONNX WebAssembly** interface with authenticated contributor accounts, crowdsourced dialect collection, and a live leaderboard.

## Features

- **3-Tab Research Workbench:**
  1. **Test & Contribute:** Client-side `2.69 MB` ONNX mic/upload testing + 1 kHz auto-bleeping + contextual feedback tied directly to the tested clip.
  2. **Leaderboard:** Authenticated community standings (`Rank`, `Contributor`, `Tier`, `Points`, `Reviews`, `Clips`, `Dialects`) with personal rank highlight.
  3. **Model & Paper:** Compact 4-stage architecture, unified BAAD-Clean benchmarks, 6-anomaly audit summary, and copyable BibTeX.
- **Authenticated Leaderboard + Optional Guest Contribution:** Anyone can test audio and contribute anonymously without logging in (counted toward dataset stats), while signed-in accounts (`HttpOnly` session cookie via Supabase Auth or local `scrypt` fallback) earn verified points and rank on the leaderboard.

---

## Local Development

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:3000`. Without Supabase env vars, accounts and contributions are stored locally under `web/.local_data/`.

---

## Deploying from GitHub to Vercel + Supabase

1. **Create a free Supabase project:**
   - Open Supabase Dashboard → **SQL Editor** → paste and run [`supabase/schema.sql`](supabase/schema.sql) (creates `public.profiles`, `public.contributions`, RLS policies, and `public.contributor_leaderboard`).
   - Open **Storage** → **New bucket** → name it `protodhoni-audio` and keep **Public bucket UNCHECKED**.
2. **Push this repository to GitHub.**
3. **Import into Vercel:**
   - Set **Root Directory** to `web`.
   - Framework Preset: `Next.js` (auto-detected).
   - Add Server Environment Variables (**do NOT prefix with `NEXT_PUBLIC_`**):
     - `SUPABASE_URL` = your Supabase project URL
     - `SUPABASE_SERVICE_ROLE_KEY` = your Supabase `service_role` secret key
     - `SUPABASE_AUDIO_BUCKET` = `protodhoni-audio`
4. Click **Deploy**.
