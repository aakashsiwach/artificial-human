import { chromium } from "playwright";
import assert from "node:assert/strict";

const baseUrl = process.env.CONTROL_ROOM_URL || "http://127.0.0.1:4173/";
const browser = await chromium.launch({
  headless: true,
  args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
});
const context = await browser.newContext({
  permissions: ["camera"],
  viewport: { width: 1440, height: 1000 },
});
const page = await context.newPage();
const apiRequests = [];
const browserErrors = [];
page.on("pageerror", (error) => browserErrors.push(error.message));
page.on("console", (message) => {
  if (message.type() === "error") browserErrors.push(message.text());
});
let cameraRequests = 0;

await page.addInitScript(() => {
  const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  window.__cameraRequestCount = 0;
  navigator.mediaDevices.getUserMedia = (...args) => {
    window.__cameraRequestCount += 1;
    return original(...args);
  };
});

await page.route("**/api/**", async (route) => {
  const request = route.request();
  const url = new URL(request.url());
  const path = url.pathname.replace(/^\/api/, "");
  const body = request.postData() || "";
  apiRequests.push({ method: request.method(), path, body, headers: request.headers() });

  if (path === "/auth/session") {
    return route.fulfill({ json: { authenticated: false, username: null, passkey_registered: false } });
  }
  if (path === "/auth/password" && request.method() === "POST") {
    return route.fulfill({ json: { authenticated: true, username: "browser-test" } });
  }
  if (path.startsWith("/brain/sessions/")) {
    return route.fulfill({ json: { session_found: false, turns: [] } });
  }
  if (path === "/brain/status") {
    return route.fulfill({ json: { configured: true, model: "browser-test-model" } });
  }
  if (path === "/brain/respond") {
    const parsed = JSON.parse(body || "{}");
    const answer = parsed.message === "format-check"
      ? "**Bold heading**\n\n| Axis | State |\n| --- | --- |\n| Neural | `active`<br>12 units |\n\n---\n\n* Item one"
      : "Hello from the browser test.";
    return route.fulfill({ json: { answer, model: "browser-test-model" } });
  }
  if (path.startsWith("/monitor/overview")) {
    return route.fulfill({ status: 503, json: { detail: "Browser test does not require backend telemetry." } });
  }
  if (path === "/identity/enrollment" && request.method() === "GET") {
    return route.fulfill({ json: [] });
  }
  if (path === "/identity/enrollment" && request.method() === "POST") {
    return route.fulfill({
      status: 201,
      json: {
        id: "browser-test-enrollment",
        content: "Browser Test",
        epistemic_status: "asserted",
        metadata: { camera_frame_uploaded: false },
      },
    });
  }
  return route.fulfill({ status: 200, json: {} });
});

page.on("request", (request) => {
  if (/image|frame|snapshot|\.jpe?g|\.png|\.webp/i.test(request.url())) cameraRequests += 1;
});

try {
  await page.goto(baseUrl, { waitUntil: "networkidle" });

  assert.equal(await page.locator("#camera-state").innerText(), "CAMERA OFF");
  assert.equal(await page.locator("#camera-preview").isVisible(), false);
  assert.equal(await page.evaluate(() => window.__cameraRequestCount), 0,
    "camera must not be requested on page load");

  // Sign in through the public UI before exercising the authenticated composer.
  await page.locator("#public-sign-in").click();
  await page.locator("#login-panel").waitFor({ state: "visible" });
  await page.locator("#login-username").fill("browser-test");
  await page.locator("#login-password").fill("test-password");
  await page.locator("#login-form button[type='submit']").click();
  try {
    await page.waitForFunction(() => !document.querySelector("#dashboard").hidden, { timeout: 5000 });
  } catch {
    const diagnostic = await page.evaluate(() => ({
      dashboardHidden: document.querySelector("#dashboard")?.hidden,
      loginError: document.querySelector("#connection-error")?.textContent,
      loginPanelHidden: document.querySelector("#login-panel")?.hidden,
    }));
    throw new Error(
      `Authentication did not open dashboard: ${JSON.stringify(diagnostic)}; ` +
      `apiRequests=${JSON.stringify(apiRequests)}; browserErrors=${JSON.stringify(browserErrors)}`
    );
  }

  // ChatGPT-style composer: Enter sends, the reply renders in the log.
  await page.locator("#chat-input").waitFor({ state: "visible" });
  await page.waitForFunction(() => !document.querySelector("#chat-input").disabled);
  await page.locator("#chat-input").fill("Hello");
  await page.locator("#chat-input").press("Enter");
  await page.getByText("Hello from the browser test.").waitFor();
  const chatRequest = apiRequests.find((item) => item.method === "POST" && item.path === "/brain/respond");
  assert.deepEqual(Object.keys(JSON.parse(chatRequest.body)).sort(), ["message", "mode", "session_id"]);

  // Markdown formatting renders tables, bold text, horizontal rules, and lists safely.
  await page.locator("#chat-input").fill("format-check");
  await page.locator("#chat-input").press("Enter");
  await page.locator(".chat-table td", { hasText: "12 units" }).waitFor();
  assert.equal(await page.locator(".chat-markdown strong", { hasText: "Bold heading" }).count(), 1);
  assert.equal(await page.locator(".chat-markdown hr.chat-rule").count(), 1);
  assert.equal(await page.locator(".chat-markdown ul.chat-list li").count(), 1);

  // One click on the composer's camera button opens the corner window and starts the camera.
  await page.locator("#camera-toggle").click();
  await page.waitForFunction(() =>
    document.querySelector("#camera-state")?.textContent?.includes("CAMERA ACTIVE")
  );
  assert.equal(await page.locator("#camera-preview").isVisible(), true);

  // The window can be dragged by its title bar and stays inside the viewport.
  const before = await page.locator("#camera-panel").boundingBox();
  const handle = await page.locator("#camera-state").boundingBox();
  await page.mouse.move(handle.x + 5, handle.y + handle.height / 2);
  await page.mouse.down();
  await page.mouse.move(handle.x - 600, handle.y - 300, { steps: 8 });
  await page.mouse.up();
  const after = await page.locator("#camera-panel").boundingBox();
  assert.ok(after.x < before.x - 300 && after.y < before.y - 200, "camera window must be draggable");
  const viewport = page.viewportSize();
  assert.ok(after.x >= 0 && after.y >= 0 && after.x + after.width <= viewport.width
    && after.y + after.height <= viewport.height, "camera window must stay inside the viewport");

  await page.locator("#camera-capture-button").click();
  await page.waitForFunction(() => {
    const image = document.querySelector("#camera-capture");
    return image && !image.hidden && image.src.startsWith("blob:");
  });

  await page.locator(".identity-enrollment summary").click();
  await page.locator("#identity-name").fill("Browser Test");
  await page.locator("#identity-assertion").check();
  await page.locator("#identity-consent").check();
  await page.locator("#identity-enroll").click();
  await page.getByText("Saved as an owner assertion.", { exact: false }).waitFor();

  const enrollment = apiRequests.find((item) =>
    item.method === "POST" && item.path === "/identity/enrollment"
  );
  assert.ok(enrollment, "text-only owner enrollment request must be sent");
  assert.deepEqual(Object.keys(JSON.parse(enrollment.body)).sort(), [
    "asserted_identity", "consent_confirmed", "description", "display_name",
  ]);
  assert.equal(JSON.parse(enrollment.body).display_name, "Browser Test");
  assert.equal(cameraRequests, 0, "no image/frame URL may be requested");
  assert.equal(
    apiRequests.some((item) => /data:image|blob:|base64|image\//i.test(item.body)
      || /image\//i.test(item.headers["content-type"] || "")),
    false,
    "no image bytes or image content type may cross the API boundary",
  );

  await page.locator("#camera-stop").click();
  assert.equal(await page.locator("#camera-state").innerText(), "CAMERA OFF");

  await page.locator("#camera-start").click();
  await page.waitForFunction(() =>
    document.querySelector("#camera-state")?.textContent?.includes("CAMERA ACTIVE")
  );

  // Closing the window from its title bar releases the camera; the composer button reopens it.
  await page.locator("#camera-close").click();
  assert.equal(await page.locator("#camera-panel").isVisible(), false);
  assert.equal(await page.locator("#camera-state").innerText(), "CAMERA OFF");
  assert.equal(await page.locator("#camera-toggle").getAttribute("aria-pressed"), "false");
  await page.locator("#camera-toggle").click();
  await page.waitForFunction(() =>
    document.querySelector("#camera-state")?.textContent?.includes("CAMERA ACTIVE")
  );

  await page.locator("#logout-button").click();
  await page.waitForFunction(() =>
    document.querySelector("#camera-state")?.textContent === "CAMERA OFF"
  );
  assert.equal(await page.locator("#camera-preview").isVisible(), false,
    "sign-out must stop the camera and remove the preview");
  assert.equal(await page.locator("#camera-panel").isVisible(), false,
    "sign-out must close the camera window");

  console.log("Camera network-boundary browser test passed.");
} finally {
  await context.close();
  await browser.close();
}
