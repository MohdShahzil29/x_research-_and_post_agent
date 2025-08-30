import "dotenv/config";
import express from "express";
import morgan from "morgan";
import { GoogleGenerativeAI } from "@google/generative-ai";
import { TwitterApi } from "twitter-api-v2";

const app = express();
app.use(express.json());
app.use(morgan("dev"));

const PORT = process.env.PORT || 3000;

// ---- Gemini setup ----
if (!process.env.GEMINI_API_KEY) {
  console.error("Missing GEMINI_API_KEY in .env");
  process.exit(1);
}
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const MODEL_ID = "gemini-1.5-flash"; // ya 'gemini-1.5-flash' for cheaper/faster

// ---- Twitter setup (OAuth 1.0a) ----
const twitterClient = new TwitterApi({
  appKey: process.env.TWITTER_API_KEY,
  appSecret: process.env.TWITTER_API_SECRET,
  accessToken: process.env.TWITTER_ACCESS_TOKEN,
  accessSecret: process.env.TWITTER_ACCESS_TOKEN_SECRET,
});

// --- Utils ---
function trimToTweet(text, maxLen = 280) {
  // remove extra spaces/newlines and keep within 280 safely
  const cleaned = text.replace(/\s+/g, " ").trim();
  if (cleaned.length <= maxLen) return cleaned;
  // reserve 1 char for ellipsis
  return cleaned.slice(0, maxLen - 1) + "…";
}

function splitIntoThread(text) {
  // split long text into 280-char chunks at sentence boundaries where possible
  const chunks = [];
  let remaining = text.replace(/\s+/g, " ").trim();

  while (remaining.length > 0) {
    if (remaining.length <= 280) {
      chunks.push(remaining);
      break;
    }
    // try to cut at last period within 260 chars to leave room for numbering
    let cut = remaining.lastIndexOf(". ", 260);
    if (cut === -1) cut = remaining.lastIndexOf(" ", 260);
    if (cut === -1) cut = 280;
    const part = remaining.slice(0, cut + 1).trim();
    chunks.push(part);
    remaining = remaining.slice(cut + 1).trim();
  }

  // add simple 1/N counters if thread
  if (chunks.length > 1) {
    const total = chunks.length;
    for (let i = 0; i < chunks.length; i++) {
      const suffix = ` (${i + 1}/${total})`;
      if (chunks[i].length + suffix.length <= 280) {
        chunks[i] = chunks[i] + suffix;
      } else {
        chunks[i] = trimToTweet(chunks[i], 280 - suffix.length) + suffix;
      }
    }
  }
  return chunks;
}

// Basic Wikipedia research (summary + 2 links)
async function wikiResearch(topic) {
  try {
    const searchUrl = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(
      topic
    )}&utf8=&format=json&srlimit=3`;
    const sRes = await fetch(searchUrl);
    const sJson = await sRes.json();
    const first = sJson?.query?.search?.[0];
    if (!first) return { summary: "", sources: [] };

    const pageTitle = first.title;
    const summaryUrl = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(
      pageTitle
    )}`;
    const sumRes = await fetch(summaryUrl);
    const sumJson = await sumRes.json();
    const summary = sumJson?.extract || "";

    const sources = (sJson?.query?.search || [])
      .slice(0, 3)
      .map(
        (r) => `https://en.wikipedia.org/wiki/${encodeURIComponent(r.title)}`
      );

    return { summary, sources };
  } catch (e) {
    console.error("wikiResearch error:", e);
    return { summary: "", sources: [] };
  }
}

async function draftTweetWithGemini({
  topic,
  researchText,
  wantHashtags = true,
  tone = "smart, crisp",
}) {
  const prompt = `
You are a social media copywriter. Write a single tweet about the topic below.
Constraints:
- Max 280 characters
- Start with a strong hook
- 1 actionable/interesting insight from the research
- Add 1–2 relevant hashtags (optional) but NEVER exceed 2
- No clickbait, no emojis overuse (0–2 max), no links
- Tone: ${tone}

Topic: ${topic}
Research (may be partial): 
"""
${researchText}
"""
Now produce ONLY the tweet text.`;

  const model = genAI.getGenerativeModel({ model: MODEL_ID });
  const result = await model.generateContent(prompt);
  const text = result.response.text();
  return trimToTweet(text);
}

async function draftThreadWithGemini({
  topic,
  researchText,
  maxTweets = 4,
  tone = "smart, crisp",
}) {
  const prompt = `
You are a social media strategist. Create a concise Twitter thread (max ${maxTweets} tweets).
Constraints for each tweet:
- <= 280 chars
- First tweet = hook
- Subsequent tweets = 1 insight each
- 1–2 relevant hashtags across the whole thread (not on every tweet)
- No links
- Tone: ${tone}

Topic: ${topic}
Research (may be partial): 
"""
${researchText}
"""
Output:
Tweet 1:
Tweet 2:
...(stop at ${maxTweets} or earlier)
`;

  const model = genAI.getGenerativeModel({ model: MODEL_ID });
  const result = await model.generateContent(prompt);
  const raw = result.response.text();

  // Parse lines starting with "Tweet X:"
  const tweets = [];
  for (const line of raw.split("\n")) {
    const m = line.match(/^Tweet\s*\d+\s*:\s*(.+)$/i);
    if (m && m[1]) tweets.push(trimToTweet(m[1]));
  }
  if (tweets.length === 0) {
    // fallback: single tweet
    tweets.push(await draftTweetWithGemini({ topic, researchText, tone }));
  }
  // hard cap to maxTweets
  return tweets.slice(0, maxTweets);
}

// ---- Routes ----

// Health
app.get("/health", (req, res) => {
  res.json({ ok: true, time: new Date().toISOString() });
});

// Dry-run: generate tweet but don't post
app.post("/generate", async (req, res) => {
  try {
    const {
      topic,
      thread = false,
      maxTweets = 4,
      tone = "smart, crisp",
    } = req.body || {};
    if (!topic) return res.status(400).json({ error: "topic is required" });

    const { summary, sources } = await wikiResearch(topic);
    const research = `${summary}\nSources:\n${sources.join("\n")}`;

    if (!thread) {
      const tweet = await draftTweetWithGemini({
        topic,
        researchText: research,
        tone,
      });
      return res.json({ draft: tweet, sources });
    } else {
      const tweets = await draftThreadWithGemini({
        topic,
        researchText: research,
        maxTweets,
        tone,
      });
      return res.json({ draft: tweets, sources });
    }
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: "Failed to generate" });
  }
});

// Post: research -> draft -> tweet
app.post("/tweet", async (req, res) => {
  try {
    const {
      topic,
      thread = false,
      maxTweets = 4,
      tone = "smart, crisp",
      dryRun = false,
    } = req.body || {};
    if (!topic) return res.status(400).json({ error: "topic is required" });

    const { summary, sources } = await wikiResearch(topic);
    const research = `${summary}\nSources:\n${sources.join("\n")}`;

    if (!thread) {
      const tweet = await draftTweetWithGemini({
        topic,
        researchText: research,
        tone,
      });
      if (dryRun) return res.json({ posted: false, draft: tweet, sources });

      const postRes = await twitterClient.v2.tweet(tweet);
      return res.json({
        posted: true,
        tweetId: postRes.data.id,
        text: tweet,
        sources,
      });
    } else {
      const tweets = await draftThreadWithGemini({
        topic,
        researchText: research,
        maxTweets,
        tone,
      });
      if (dryRun) return res.json({ posted: false, draft: tweets, sources });

      // Post thread: first tweet, then replies
      const first = await twitterClient.v2.tweet(tweets[0]);
      let lastId = first.data.id;
      for (let i = 1; i < tweets.length; i++) {
        const r = await twitterClient.v2.reply(tweets[i], lastId);
        lastId = r.data.id;
      }
      return res.json({
        posted: true,
        firstTweetId: first.data.id,
        count: tweets.length,
        sources,
      });
    }
  } catch (e) {
    console.error("Tweet error:", e?.data || e);
    res.status(500).json({
      error: "Failed to post tweet",
      details: e?.data || e?.message || String(e),
    });
  }
});

app.listen(PORT, () => {
  console.log(`Tweet agent running on http://localhost:${PORT}`);
});
