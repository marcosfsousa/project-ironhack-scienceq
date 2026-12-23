import { test, expect, type Page, type Route } from "@playwright/test";
import { CATALOG_FIXTURE } from "../src/data/fixtures";
import { stubOffOrigin } from "./net-fixture";

// The server decides whether videos can be added (GET /api/config). The UI must
// treat everything except an explicit `true` as off.

const URL_TEXT = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
const PAUSED_REPLY = "Adding videos is paused at the moment.";

/** Load the app with the given /api/config handler; returns the POSTs it makes. */
async function open(page: Page, config: (route: Route) => unknown) {
  const posts: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST") posts.push(new URL(r.url()).pathname);
  });
  await stubOffOrigin(page);
  await page.route("/api/catalog", (route) => route.fulfill({ json: CATALOG_FIXTURE }));
  await page.route("/api/chat/stream", (route) =>
    route.fulfill({
      contentType: "text/event-stream",
      body: `data: ${PAUSED_REPLY}\n\ndata: [DONE]\n\n`,
    })
  );
  await page.route("/api/ingest", (route) =>
    route.fulfill({ status: 202, json: { job_id: "j1", status: "pending" } })
  );
  await page.route("/api/ingest/j1", (route) => route.fulfill({ json: { status: "pending" } }));
  await page.route("/api/config", config);
  await page.goto("/");
  return posts;
}

const addButton = (page: Page) => page.getByRole("button", { name: "Index a YouTube video" });
const heroSentence = (page: Page) => page.getByText(/paste any YouTube URL/i);
const composer = (page: Page) => page.getByPlaceholder(/^ask about the videos/i);

async function submitLink(page: Page) {
  await composer(page).fill(URL_TEXT);
  await composer(page).press("Enter");
}

const OFF_CASES: Record<string, (route: Route) => unknown> = {
  "the setting is off": (r) => r.fulfill({ json: { ingest_enabled: false } }),
  "/api/config returns an error": (r) => r.fulfill({ status: 500, json: { ingest_enabled: true } }),
  "/api/config is unreachable": (r) => r.abort(),
  "/api/config returns HTML": (r) => r.fulfill({ contentType: "text/html", body: "<html></html>" }),
  "/api/config returns another shape": (r) => r.fulfill({ json: { ingest_enabled: "true" } }),
};

for (const [name, config] of Object.entries(OFF_CASES)) {
  test(`adding videos is hidden when ${name}`, async ({ page }) => {
    const posts = await open(page, config);
    await page.waitForLoadState("networkidle");

    await expect(composer(page)).toHaveAttribute("placeholder", "Ask about the videos…");
    await expect(addButton(page)).toHaveCount(0);
    await expect(heroSentence(page)).toHaveCount(0);

    await submitLink(page);
    await expect(page.getByText(PAUSED_REPLY)).toBeVisible();
    expect(posts).toEqual(["/api/chat/stream"]);
  });
}

test("adding videos is hidden while /api/config is loading", async ({ page }) => {
  await open(page, () => {}); // never answered
  await expect(composer(page)).toHaveAttribute("placeholder", "Ask about the videos…");
  await expect(addButton(page)).toHaveCount(0);
  await expect(heroSentence(page)).toHaveCount(0);
});

test("adding videos works when the setting is on", async ({ page, isMobile }) => {
  const posts = await open(page, (r) => r.fulfill({ json: { ingest_enabled: true } }));

  await expect(addButton(page)).toBeVisible();
  await expect(heroSentence(page)).toBeVisible();
  if (!isMobile) await expect(composer(page)).toHaveAttribute("placeholder", /YouTube URL/);

  await submitLink(page);
  await expect(page.getByText("Indexing video", { exact: true })).toBeVisible();
  expect(posts).toEqual(["/api/ingest"]);
});
