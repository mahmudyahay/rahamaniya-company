-- =====================================================================
-- Rahamaniya Fertilizer Company - Cloud Attendance System
-- Run this once in: Supabase -> SQL Editor -> New query
-- Use a NEW Supabase project for this system (do not reuse the
-- university project: both use tables called "users" and
-- "face_embeddings").
-- =====================================================================

-- Staff who can sign in to the system (admins and supervisors)
create table users (
    id            bigint generated always as identity primary key,
    username      text unique not null,
    password_hash text not null,
    name          text not null,
    role          text not null check (role in ('admin', 'supervisor')),
    created_at    timestamptz default now()
);

-- Employees of the company (they do NOT sign in; they clock in by face)
create table employees (
    id            bigint generated always as identity primary key,
    employee_id   text unique not null,
    name          text not null,
    department    text not null,
    position      text,
    status        text not null default 'active'
                  check (status in ('active', 'inactive')),
    registered_at timestamptz default now()
);

-- One saved face embedding (512 numbers) per employee
create table face_embeddings (
    id          bigint generated always as identity primary key,
    employee_id text unique not null references employees(employee_id),
    embedding   jsonb not null,
    updated_at  timestamptz default now()
);

-- One row per employee per day
create table attendance (
    id           bigint generated always as identity primary key,
    employee_id  text not null references employees(employee_id),
    name         text not null,
    department   text,
    work_date    date not null,
    clock_in     timestamptz not null,
    clock_out    timestamptz,
    status       text not null default 'on_time'
                 check (status in ('on_time', 'late')),
    distance_in  real,
    distance_out real,
    unique (employee_id, work_date)
);

create index attendance_work_date_idx on attendance (work_date);

-- Company settings (work start time, grace period)
create table settings (
    key   text primary key,
    value text not null
);

insert into settings (key, value) values
    ('work_start', '08:00'),
    ('grace_minutes', '15');

-- ---------------------------------------------------------------------
-- Security: this system stores biometric data, so lock the tables down.
-- Row Level Security is switched ON with NO policies, which blocks the
-- public (anon) key completely. The app connects with the project's
-- SECRET / service_role key, which only ever lives in Streamlit's
-- server-side secrets and never reaches a browser.
-- ---------------------------------------------------------------------
alter table users           enable row level security;
alter table employees       enable row level security;
alter table face_embeddings enable row level security;
alter table attendance      enable row level security;
alter table settings        enable row level security;
