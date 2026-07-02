# Action Tickets (Open Loops)

Every proactive reach-out is an **Action Ticket** with a Discord **thread**. No free-floating "message I sent"—context is the thread.

## Config

- **`actions_board_channel_id`** — Discord channel ID for the board (e.g. `#actions-board`). If set, guardian check-ins (and any future proactive flows) create a ticket + thread and DM you with the link.
- **`actions_ticket_stale_days`** — Days without activity before a ticket can be marked STALE (default `7`).
- **`actions_next_ping_hours`** — Hours before the bot can follow up again in the same ticket (default `12`).

Add **`actions_board_channel_id`** to `config.json` and put the board channel in **`allowed_channel_ids`** so the bot can read/write there and in its threads.

## Flow

1. **Bot discovers something actionable** (e.g. guardian check-in: you’ve been away, or struggling, or sentiment drift).
2. **Creates a ticket** (e.g. `A-1042`) with: type, goal, request, context_snapshot, status `WAITING_ON_TRAVIS`, next_action_rule.
3. **Posts parent message** on the board: `A-1042 — Check-in: … • Status: WAITING_ON_TRAVIS • Priority: P3 • Attempts: 1`
4. **Creates a thread** from that message; first message in thread = goal, what I need from you, why I reached out, status, next ping.
5. **DMs you** with ticket id, goal, request, and **link to the thread**. Reply in the thread so everything stays in one place.

When you say **"what's up"** / **"inbox"** / **"open loops"** / **"any updates"**, the bot lists your OPEN / WAITING_ON_TRAVIS / STALE tickets with **links to each thread**.

When you **reply in a ticket thread**, the bot marks that ticket **IN_PROGRESS** and logs your reply.

**Follow-ups:** The bot never pings again without a ticket. If it follows up, it reuses the **same** ticket: posts in that thread ("Attempt #2: Following up on A-1042: [goal]…") and DMs you with the same thread link.

## Ticket fields (stored in `state/action_tickets/A-XXXX.json`)

- `ticket_id`, `type` (Idea / Decision Needed / Bug / Follow-up / Research / Reminder / Check-in)
- `goal`, `request`, `context_snapshot`
- `created_at`, `last_ping_at`, `attempt_count`
- `status`: OPEN | WAITING_ON_TRAVIS | IN_PROGRESS | RESOLVED | STALE
- `priority`: P1–P4
- `owner`, `target_user_id`, `target_display_name`, `guild_id`
- `next_action_rule`, `next_ping_hours`
- `discord_channel_id`, `discord_thread_id`, `discord_parent_message_id`
- `log`: list of { at, event, detail }

## Status transitions

- **OPEN** → ticket created  
- **WAITING_ON_TRAVIS** → bot has asked you for something  
- **IN_PROGRESS** → you replied in the thread; bot continues from there  
- **RESOLVED** → ticket done (manual or future automation)  
- **STALE** → no activity for N days (future: bot summarizes and asks whether to close)

## Design rule

The bot is **not** allowed to follow up unless it can reference a **Ticket ID** and a **Goal**. So every follow-up looks like: *"Following up on A-1042: [goal]. [request]. [link]"*.
