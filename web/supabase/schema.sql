-- ProtoDhoni Authenticated Contributor Profiles, Feedback & Audio Schema
-- Run this in Supabase SQL Editor (Dashboard -> SQL Editor -> New Query)

create extension if not exists pgcrypto;

-- 1. Public contributor profiles linked 1:1 to Supabase auth.users
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  username text unique not null
    check (username ~ '^[a-zA-Z0-9_-]{3,24}$'),
  display_name text not null
    check (char_length(display_name) between 2 and 40),
  default_district text not null default 'Dhaka',
  created_at timestamptz not null default now()
);

alter table public.profiles enable row level security;

drop policy if exists "Users read own profile" on public.profiles;
create policy "Users read own profile" on public.profiles
  for select to authenticated
  using ((select auth.uid()) = id);

drop policy if exists "Users insert own profile" on public.profiles;
create policy "Users insert own profile" on public.profiles
  for insert to authenticated
  with check ((select auth.uid()) = id);

drop policy if exists "Users update own profile" on public.profiles;
create policy "Users update own profile" on public.profiles
  for update to authenticated
  using ((select auth.uid()) = id)
  with check ((select auth.uid()) = id);

-- 2. Verified & anonymous feedback + opt-in audio contributions
create table if not exists public.contributions (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  user_id uuid references public.profiles(id) on delete set null,
  is_anonymous boolean not null default false,
  contributor_handle text not null
    check (char_length(contributor_handle) between 3 and 24),
  verdict text not null
    check (verdict in ('correct', 'false_alarm', 'missed_abusive', 'wrong_word')),
  model_decision text not null
    check (model_decision in ('ABUSIVE', 'SUSPECTED_UNSEEN', 'NON_ABUSIVE')),
  predicted_word text,
  matched_root text,
  actual_word text,
  district text not null default 'Dhaka',
  environment text not null default 'quiet'
    check (environment in ('quiet', 'moderate_noise', 'loud_street')),
  duration_sec real not null default 1.5
    check (duration_sec > 0 and duration_sec <= 15.0),
  confidence real not null default 0.0,
  margin_score real not null default 0.0,
  audio_donated boolean not null default false,
  audio_path text,
  points_awarded integer not null default 10
    check (points_awarded >= 0 and points_awarded <= 100),
  notes text
);

-- Enable Row Level Security (API routes use SUPABASE_SERVICE_ROLE_KEY; no direct anon writes)
alter table public.contributions enable row level security;

create index if not exists idx_contributions_user_id
  on public.contributions (user_id);

create index if not exists idx_contributions_handle
  on public.contributions (contributor_handle);

create index if not exists idx_contributions_created_at_desc
  on public.contributions (created_at desc);

create index if not exists idx_contributions_district
  on public.contributions (district);

-- 3. Security-invoker aggregate leaderboard view (authenticated contributors only)
create or replace view public.contributor_leaderboard
with (security_invoker = true) as
select
  user_id,
  contributor_handle,
  sum(points_awarded)::bigint as total_points,
  count(*)::bigint as total_reviews,
  count(*) filter (where audio_donated)::bigint as audio_clips_donated,
  count(*) filter (where verdict <> 'correct')::bigint as corrections_submitted,
  array_agg(distinct district) as districts_covered,
  max(created_at) as last_active_at
from public.contributions
where user_id is not null and not is_anonymous
group by user_id, contributor_handle
order by total_points desc, audio_clips_donated desc, last_active_at desc;

-- Storage setup note:
-- In Supabase Dashboard -> Storage -> Create a NEW PRIVATE bucket named:
--   protodhoni-audio
-- Keep "Public bucket" UNCHECKED so donated research clips stay private.
