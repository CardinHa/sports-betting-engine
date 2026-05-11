"""Historical backfill pipeline for UFC bouts.

Scrapes UFCStats.com for completed events from `from_year` onwards,
stores fighters, bouts, results, and per-fighter stats in the DB.

Idempotent: already-stored bouts are skipped (by ext_id).
Graceful: per-fight errors are logged and skipped, not fatal.
"""
from __future__ import annotations

import signal
from dataclasses import dataclass, field

from sbx.core.logging import get_logger
from sbx.data.db import migrate, session_scope
from sbx.data.repo import (
    get_bout_by_ext_id,
    get_fighter_by_ext_id,
    upsert_bout,
    upsert_bout_result,
    upsert_bout_stats,
    upsert_fighter,
)
from sbx.providers.ufc_stats_scraper import (
    _slug_from_url,
    scrape_completed_events,
    scrape_event,
    scrape_fight_stats,
    scrape_fighter,
)

log = get_logger(__name__)

_stop_requested = False


def _handle_sigint(signum, frame):
    global _stop_requested
    _stop_requested = True
    log.warning("backfill_ufc_sigint", msg="completing current event then stopping")


@dataclass
class UfcBackfillResult:
    events_processed: int = 0
    events_skipped: int = 0
    bouts_stored: int = 0
    fighters_stored: int = 0
    errors: list[str] = field(default_factory=list)
    errors_count: int = 0


def _ensure_fighter(fighter_url: str, name_hint: str) -> str | None:
    """Scrape and upsert a fighter. Returns ext_id or None on failure."""
    ext_id = _slug_from_url(fighter_url)
    with session_scope() as s:
        existing = get_fighter_by_ext_id(s, ext_id)
        if existing:
            return ext_id

    profile = scrape_fighter(fighter_url)
    if profile is None:
        log.warning("ufc_fighter_scrape_failed", url=fighter_url)
        return None

    with session_scope() as s:
        upsert_fighter(
            s,
            ext_id=ext_id,
            name=profile.name or name_hint,
            height_in=profile.height_in,
            reach_in=profile.reach_in,
            stance=profile.stance,
            dob=profile.dob,
            weight_class=profile.weight_class,
        )
    return ext_id


def backfill_ufc(from_year: int = 2018, force: bool = False) -> UfcBackfillResult:
    """Scrape and store all UFC events from `from_year` to present."""
    global _stop_requested
    _stop_requested = False
    signal.signal(signal.SIGINT, _handle_sigint)

    migrate()
    result = UfcBackfillResult()

    events = scrape_completed_events(from_year=from_year)
    log.info("ufc_backfill_start", events=len(events), from_year=from_year)

    for event_stub in events:
        if _stop_requested:
            log.info("ufc_backfill_stopped")
            break

        if event_stub.date is None:
            log.warning("ufc_event_no_date", ufc_event=event_stub.name)
            result.events_skipped += 1
            continue

        log.info("ufc_event_start", ufc_event=event_stub.name, date=str(event_stub.date))

        try:
            event_detail = scrape_event(event_stub)
        except Exception as e:
            msg = f"Event scrape failed: {event_stub.name}: {e}"
            log.error("ufc_event_scrape_error", ufc_event=event_stub.name, error=str(e))
            result.errors.append(msg)
            continue

        fights_done = 0
        for fight in event_detail.fights:
            if _stop_requested:
                break

            fight_ext_id = _slug_from_url(fight.url) if fight.url else None
            if not fight_ext_id:
                continue

            # Idempotency check
            if not force:
                with session_scope() as s:
                    if get_bout_by_ext_id(s, fight_ext_id):
                        continue

            try:
                # Ensure both fighters exist in DB
                fa_ext_id = _ensure_fighter(fight.fighter_a_url, fight.fighter_a_name)
                fb_ext_id = _ensure_fighter(fight.fighter_b_url, fight.fighter_b_name)
                if not fa_ext_id or not fb_ext_id:
                    result.errors.append(f"Missing fighter for {fight_ext_id}")
                    continue

                with session_scope() as s:
                    fa = get_fighter_by_ext_id(s, fa_ext_id)
                    fb = get_fighter_by_ext_id(s, fb_ext_id)
                    if not fa or not fb:
                        continue

                    is_title = any(
                        kw in (fight.weight_class or "").lower()
                        for kw in ("title", "championship", "interim")
                    )
                    bout = upsert_bout(
                        s,
                        ext_id=fight_ext_id,
                        event_name=event_stub.name,
                        event_date=event_stub.date,
                        fighter_a_id=fa.id,
                        fighter_b_id=fb.id,
                        weight_class=fight.weight_class,
                        scheduled_rounds=5 if is_title else 3,
                        is_title_fight=1 if is_title else 0,
                        status="completed",
                        source="ufcstats",
                    )
                    if bout is None:
                        raise RuntimeError(f"upsert_bout returned None for {fight_ext_id}")

                    # Winner
                    winner_id: int | None = None
                    if fight.winner_name:
                        if fight.winner_name == fight.fighter_a_name:
                            winner_id = fa.id
                        elif fight.winner_name == fight.fighter_b_name:
                            winner_id = fb.id

                    upsert_bout_result(
                        s,
                        bout_id=bout.id,
                        winner_id=winner_id,
                        method=fight.method,
                        end_round=fight.end_round,
                        end_time=fight.end_time,
                        source="ufcstats",
                    )

                # Per-fight stats (separate session — optional, don't fail the bout)
                try:
                    stats_rows = scrape_fight_stats(fight.url)
                    with session_scope() as s:
                        fa_db = get_fighter_by_ext_id(s, fa_ext_id)
                        fb_db = get_fighter_by_ext_id(s, fb_ext_id)
                        bout_db = get_bout_by_ext_id(s, fight_ext_id)
                        if bout_db and fa_db and fb_db:
                            fighter_url_map = {
                                fight.fighter_a_url: fa_db.id,
                                fight.fighter_b_url: fb_db.id,
                            }
                            for sr in stats_rows:
                                fid = fighter_url_map.get(sr.fighter_url)
                                if fid is None:
                                    continue
                                upsert_bout_stats(
                                    s,
                                    bout_id=bout_db.id,
                                    fighter_id=fid,
                                    sig_strikes_landed=sr.sig_strikes_landed,
                                    sig_strikes_attempted=sr.sig_strikes_attempted,
                                    total_strikes_landed=sr.total_strikes_landed,
                                    takedowns_landed=sr.takedowns_landed,
                                    takedowns_attempted=sr.takedowns_attempted,
                                    sub_attempts=sr.sub_attempts,
                                    knockdowns=sr.knockdowns,
                                    ctrl_seconds=sr.ctrl_seconds,
                                )
                except Exception as e:
                    log.warning("ufc_stats_scrape_failed", fight=fight_ext_id, error=str(e))

                fights_done += 1
                result.bouts_stored += 1
                result.fighters_stored += 2

            except Exception as e:
                msg = f"Fight {fight_ext_id}: {e}"
                log.error("ufc_fight_error", fight=fight_ext_id, error=str(e))
                result.errors.append(msg)

        log.info("ufc_event_done", ufc_event=event_stub.name, fights=fights_done)
        result.events_processed += 1

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    log.info(
        "ufc_backfill_complete",
        events=result.events_processed,
        bouts=result.bouts_stored,
        errors=len(result.errors),
    )
    return result
