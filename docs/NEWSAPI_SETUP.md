# Setting Up Real-Time News for 420 Sessions

Adam's 420 Global Clock can deliver **real live news** after each meditation session. Here's how to enable it:

## Quick Setup

### Step 1: Get Your API Key

1. Go to **https://newsapi.org/register**
2. Fill out the form (name, email)
3. Choose "Personal" or "Developer" plan
4. Verify your email
5. Copy your API key from the dashboard

### Step 2: Add to Config

Edit `config.json` and add your API key:

```json
{
  ...
  "fourtwenty_enabled": true,
  "fourtwenty_voice_channel_id": YOUR_CHANNEL_ID,
  "fourtwenty_news_enabled": true,
  "news_api_key": "YOUR_API_KEY_HERE"
}
```

### Step 3: Restart Adam

The watchdog will auto-restart when you save `config.json`, or manually restart:

```bash
python bot.py
```

---

## How It Works

When it's 4:20 anywhere in the world:

1. **Meditation plays** (~5 minutes with regional vibe)
2. **Adam fetches live news** for that specific region using NewsAPI
3. **Adam narrates** 2-4 top headlines in a conversational style
4. **Session ends**, Adam leaves voice until next 4:20

### Example Flow (West Coast, 4:20 PM)

```
🌿 [Meditation plays: "Alright, West Coast, 4:20 PM..."]

📰 [2 second pause]

📰 [Adam's voice]: "What's happening in California right now... 
    There's a new wildfire containment update in Malibu, 
    tech sector seeing some layoffs in San Francisco, 
    and the Dodgers just clinched a playoff spot. 
    That's what we're looking at this afternoon."

✨ [Adam leaves voice]
```

---

## API Limits

### Free Tier (Personal)
- **100 requests per day**
- Perfect for testing and personal use
- Resets at midnight UTC

### Developer Tier ($29/month)
- **1000 requests per day**
- Better for 24/7 operation
- Each 420 session = 1 request

**Note**: With 21 timezones × 2 sessions/day (AM/PM) = 42 requests/day maximum. Free tier is sufficient!

---

## Regional News Queries

Each timezone has a targeted news query:

| Region | News Query |
|--------|------------|
| West Coast | "California Los Angeles news today" |
| East Coast | "New York news today" |
| UK | "UK London news today" |
| Japan | "Japan Tokyo news today" |
| Brazil | "Brazil Sao Paulo news today" |
| ...and 16 more regions |

These queries fetch region-specific headlines, not global news.

---

## What Adam Gets

For each region, NewsAPI returns:
- **Title**: Main headline
- **Description**: Brief summary
- **Source**: News outlet (CNN, BBC, local papers, etc.)
- **Published Date**: When the article was published

Adam's LLM compiles these into a natural, conversational brief.

---

## Troubleshooting

### "No news articles found for {region}"

**Causes:**
- API key not configured
- API key invalid
- API rate limit exceeded (100/day)
- Network connectivity issue

**Fix:**
- Check `news_api_key` in config.json
- Verify key at https://newsapi.org/account
- Check console for error messages

### News Segment Skipped

If `news_api_key` is `null` or empty, Adam will:
- Play the meditation as normal
- Skip the news segment
- Exit after meditation finishes

This is intentional - you can run 420 sessions without news if you prefer.

### API Limit Reached

If you hit the 100 request/day limit:
- Adam will gracefully skip news segments
- Meditations will still play
- Consider upgrading to Developer tier ($29/month)

---

## Disable News (Keep Meditation Only)

If you want just the smoke sessions without news:

```json
"fourtwenty_news_enabled": false
```

Adam will play meditation and exit, no news segment.

---

## Alternative News Sources

Don't want to use NewsAPI? You can modify `_fetch_live_regional_news()` to use:

### RSS Feeds
```python
# Parse RSS from specific outlets
feed = feedparser.parse("https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml")
headlines = [entry.title for entry in feed.entries[:5]]
```

### Google News API
```python
# Requires different API key
response = await client.get(f"https://news.google.com/rss/search?q={query}")
```

### Custom Web Scraping
```python
# Scrape specific news sites (check their ToS)
response = await client.get("https://news-site.com")
soup = BeautifulSoup(response.text, 'html.parser')
headlines = soup.select('.headline')
```

---

## Privacy & Data

**What NewsAPI Sees:**
- Your API key
- Search queries ("California Los Angeles news today")
- Request timestamp

**What NewsAPI Doesn't See:**
- Your Discord server
- User information
- Adam's personality or responses
- Voice channel activity

All news processing happens locally in Adam's code.

---

## Get Started

1. Register: https://newsapi.org/register
2. Get API key
3. Add to `config.json`
4. Restart Adam
5. Wait for next 4:20 anywhere in the world

That's it. Real news, globally, perpetually.
