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
    return route.fulfill({ json: { authenticated: true, username: "browser-test", passkey_registered: false } });
  }
  if (path.startsWith("/brain/sessions/")) {
    return route.fulfill({ json: { session_found: false, turns: [] } });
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

  await page.locator("#camera-toggle").click();
  await page.locator("#camera-start").click();
  await page.waitForFunction(() =>
    document.querySelector("#camera-state")?.textContent?.includes("CAMERA ACTIVE")
  );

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
  await page.locator("#logout-button").click();
  await page.waitForFunction(() =>
    document.querySelector("#camera-state")?.textContent === "CAMERA OFF"
  );
  assert.equal(await page.locator("#camera-preview").isVisible(), false,
    "sign-out must stop the camera and remove the preview");

  console.log("Camera network-boundary browser test passed.");
} finally {
  await context.close();
  await browser.close();
}
