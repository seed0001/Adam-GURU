# Nostradamus Feature

Adam’s Nostradamus feature combines **factual quatrains** from Nostradamus’s *Les Prophéties* (1555) with the **current date** and **local news headlines** to produce a short reading. Adam presents the quatrains, gives a grounded interpretation, and notes any thematic overlap with current events—without claiming Nostradamus predicted anything.

---

## Overview

When a user triggers the feature, Adam:

1. Uses the **current month and year**
2. Selects **two real quatrains** from a curated list of 18
3. Fetches **news headlines** for the user’s region (from their profile)
4. Asks the LLM to present the quatrains, interpret them, and point out any thematic resonance with the headlines

The tone is awareness and curiosity, not prophecy or doom.

---

## How to Use

### Trigger phrases

- `nostradamus`
- `what does nostradamus say`
- `nostradamus prediction`
- `nostradamus prophecy`
- `prophecy for today`
- `nostradamus reading`
- `what does nostradamus predict`

### Region

News is fetched for the **user who ran the command**, using their profile region.

- If they have a region set: `set my region to Birmingham Alabama` → news for Birmingham, Alabama
- If they don’t: fallback from config (`nostradamus_news_region`)

---

## How It Works

### 1. Quatrain selection

- 18 quatrains are stored in `NOSTRADAMUS_QUATRAINS` (from *Les Prophéties* via Sacred-Texts)
- Selection is deterministic by month and year:
  - `idx = (year * 12 + month) % len(NOSTRADAMUS_QUATRAINS)`
  - Two quatrains are chosen: one at `idx`, one at `(idx + 7) % len`
- Same month/year always yields the same pair

### 2. News fetch

- Uses NewsAPI.org (`news_api_key` in config)
- Query: `{region} news {month year}` (e.g. `Birmingham Alabama news February 2026`)
- Up to 5 articles (title, description, source)
- If no API key or no results, Adam still shows the quatrains and briefly notes that news couldn’t be fetched

### 3. LLM synthesis

Adam receives:

- The current date
- The two quatrains (century, number, text)
- The headlines for the user’s region

Prompt constraints:

- Present the quatrains in Adam’s voice
- Give a brief, grounded interpretation
- If headlines resonate thematically (war, famine, upheaval, natural events, leadership, etc.), note it without claiming prediction
- Use phrases like “I notice a headline about X—there’s an echo here.”
- Stay curious, not credulous; guardian, not doomsayer
- Aim for 200–300 words

---

## Data Sources

### Quatrains

- From *Les Prophéties* (1555)
- English translations from Sacred-Texts (public domain)
- Format: `(century, quatrain_number, english_text)`
- 18 quatrains spanning Centuries I–X

### News

- NewsAPI.org
- Requires `news_api_key` in `config.json`
- Region comes from the user’s profile or config fallback

---

## Configuration

In `config.json`:

```json
{
  "news_api_key": "your_newsapi_key",
  "nostradamus_news_region": "Alabama United States"
}
```

- **`news_api_key`** – Required for news. Without it, only quatrains are shown.
- **`nostradamus_news_region`** – Default region when a user has no region set in their profile.

---

## Region for News

Region is taken from the user’s profile:

1. **Set explicitly:** `set my region to Birmingham Alabama`, `my region is New York`, etc.
2. **Extracted from chat:** e.g. “I live in Alabama”, “I’m from Birmingham”
3. **Fallback:** `nostradamus_news_region` from config

The same region is used for:

- Nostradamus headlines
- The standalone `news` command

---

## Related Commands

- **`news`** / **`headlines`** – Top headlines for the user’s region
- **`set my region to X`** – Save the user’s region for news and Nostradamus

---

## Technical Notes

- **Function:** `_generate_nostradamus_response(region: str)`
- **Location:** `bot.py` (around line 5389)
- **Dependencies:** `call_ollama`, `_fetch_live_regional_news`, `NEWS_API_KEY`
- **Output:** ~200–300 words, capped at 2000 characters for Discord
