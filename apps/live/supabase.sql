-- Run once in the Supabase SQL editor.
create table if not exists live_minutes (
  user_id text not null,
  time    text not null,        -- local time, 'YYYY-MM-DD HH:MM'
  data    jsonb not null,       -- one row of data_processing/session.py
  primary key (user_id, time)
);
-- No policies: only the server's secret key can read or write; the public key sees nothing.
alter table live_minutes enable row level security;
