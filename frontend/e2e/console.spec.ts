import { expect, test, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";

const analyst = process.env.FRAUDSHIELD_E2E_ANALYST_KEY;
const admin = process.env.FRAUDSHIELD_E2E_ADMIN_KEY;
const replay = process.env.FRAUDSHIELD_E2E_DEMO_STREAM;
if (!analyst || !admin || !replay) throw new Error("Configure E2E analyst and admin keys and a scored replay fixture.");

async function signIn(page: Page, key = analyst) {
  const response = await page.request.post("/api/session", { data: { key } });
  expect(response.ok(), await response.text()).toBeTruthy();
}
async function stream(page: Page, id = replay) {
  await page.getByLabel("Data stream").selectOption(id!);
}
async function raw(page: Page, path: string) {
  const response = await page.request.get("/api/service/" + path);
  expect(response.ok(), await response.text()).toBeTruthy();
  return response.json();
}

test("authenticates analyst roles, settings, theme switching, and system health", async ({ page }) => {
  const workspaceAccess = page.getByRole("main").locator("section").filter({
    has: page.getByRole("heading", { name: "Workspace access", exact: true }),
  });
  const signedOut = workspaceAccess.getByText("Signed out", { exact: true });
  await page.goto("/settings");
  await expect(signedOut).toBeVisible();
  await page.getByLabel("Access key").fill("incorrect-key");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "Access key rejected" })).toBeVisible();
  await page.getByLabel("Access key").fill(analyst);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Fraud Analyst", { exact: true }).first()).toBeVisible();
  await page.getByLabel("New analyst identifier").fill("console-e2e");
  await page.getByRole("button", { name: "Save identifier" }).click();
  await expect(page.getByText("console-e2e", { exact: true })).toBeVisible();
  await page.getByRole("link", { name: "System Health", exact: true }).click();
  await expect(page.getByRole("heading", { name: "System Health" })).toBeVisible();
  await page.getByRole("button", { name: "Refresh status" }).click();
  await expect(page.getByText("Ready", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Toggle color theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.getByRole("button", { name: "Toggle color theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await page.goto("/settings");
  await expect(page.getByText("console-e2e", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(signedOut).toBeVisible();
  expect((await page.request.get("/api/service/v1/models/versions")).status()).toBe(401);
});

test("renders real dashboard charts, date and domain filters, and the mobile menu", async ({ page }) => {
  await signIn(page);
  await page.goto("/");
  await expect(page.getByText("No transaction activity")).toBeVisible();
  await stream(page);
  const data = await raw(page, "v1/console/overview?stream=" + replay);
  const total = page.locator(".metric-card").filter({ hasText: "Transactions processed" });
  await expect(total).toContainText(String(data.total));
  await expect(page.getByRole("img", { name: "Transactions and alerts over time" })).toBeVisible();
  await page.getByRole("button", { name: "Alerts", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Fraud alerts over time" })).toBeVisible();
  await page.getByRole("button", { name: "Volume", exact: true }).click();
  await page.getByLabel("Payment domain").selectOption("crypto");
  const crypto = await raw(page, "v1/console/overview?stream=" + replay + "&domain=crypto");
  await expect(total).toContainText(String(crypto.total));
  await page.getByLabel("Overview date range").selectOption("custom");
  await page.getByLabel("From (UTC)").fill("2099-01-01");
  await expect(page.getByText("No transaction activity")).toBeVisible();
  await page.getByLabel("Overview date range").selectOption("");
  await page.getByLabel("Payment domain").selectOption("");
  await expect(total).toContainText(String(data.total));
  await page.screenshot({ path: "test-results/overview-desktop.png", fullPage: true, animations: "disabled" });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Open navigation" }).click();
  await expect(page.getByRole("navigation")).toBeVisible();
  await page.getByRole("link", { name: "Model Performance", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Model Performance" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(391);
  await page.screenshot({ path: "test-results/models-mobile.png", fullPage: true, animations: "disabled" });
});

test("matches all six benchmark bundles and their charts to the backend", async ({ page }) => {
  await signIn(page);
  await page.goto("/models");
  await expect(page.getByLabel("Evaluation protocol")).toHaveValue("temporal");
  for (const dataset of ["ieee", "handbook", "elliptic_tx"]) {
    await page.getByLabel("Dataset", { exact: true }).selectOption(dataset);
    for (const protocol of ["temporal", "reference"]) {
      await page.getByLabel("Evaluation protocol").selectOption(protocol);
      const source = await raw(page, `v1/models/performance?dataset=${dataset}&protocol=${protocol}`);
      const metric = page.locator(".metric-card").filter({ hasText: "Average precision" });
      await expect(metric).toContainText(source.metrics.pr_auc.toFixed(4));
      await expect(page.getByText(source.run_id, { exact: true })).toBeVisible();
      await expect(page.getByRole("table", { name: "Confusion matrix" })).toContainText(
        new Intl.NumberFormat("en-US").format(source.metrics.confusion_matrix[1][1]));
      const image = page.getByRole("img", { name: /Stored evaluation plots/ });
      await expect(image).toHaveAttribute("src", new RegExp("dataset=" + dataset + ".*protocol=" + protocol));
      await expect.poll(() => image.evaluate(element => (element as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
      await expect(page.getByRole("img", { name: "Top ten saved feature importance values" })).toBeVisible();
    }
  }
  await page.screenshot({ path: "test-results/benchmark-desktop.png", fullPage: true, animations: "disabled" });
  await page.getByRole("link", { name: "Experiment Comparison", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Development candidates" })).toBeVisible();
  await page.getByLabel("Dataset", { exact: true }).selectOption("synthetic_payment");
  await expect(page.getByText("Rule-based baseline", { exact: true })).toBeVisible();
  await expect(page.getByText("Transformer", { exact: true })).toBeVisible();
  await page.getByRole("link", { name: "Feature Intelligence", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Feature availability" })).toBeVisible();
});

test("filters and exports transactions and persists investigation actions", async ({ page }) => {
  await signIn(page);
  await page.goto("/transactions");
  await stream(page);
  await expect(page.getByRole("table", { name: "Transaction records" })).toBeVisible();
  await page.getByRole("button", { name: "Next", exact: true }).click();
  await expect(page.getByText(/Page 2 of/)).toBeVisible();
  await page.getByRole("button", { name: "Previous", exact: true }).click();
  await page.getByRole("button", { name: "Risk", exact: true }).click();
  await expect(page.getByRole("columnheader", { name: "Risk" })).toHaveAttribute("aria-sort", /ascending|descending/);
  await page.getByLabel("Payment type").selectOption("debit_card");
  await page.getByLabel("Decision", { exact: true }).selectOption("block");
  await page.getByLabel("Minimum risk").selectOption("50");
  const { items } = await raw(page, "v1/console/records?stream=" + replay + "&payment_type=debit_card&decision=block&risk_min=50&limit=1");
  const id = items[0].event.transaction_id;
  await page.getByLabel("Search records").fill(id);
  const downloaded = page.waitForEvent("download");
  await page.getByRole("link", { name: "Export CSV" }).click();
  const file = await downloaded;
  expect(await readFile((await file.path())!, "utf-8")).toContain(id);
  await page.getByRole("link", { name: id, exact: true }).click();
  await expect(page.getByRole("heading", { name: "Transaction investigation" })).toBeVisible();
  await expect(page.getByRole("img", { name: "Largest signed SHAP contributions" })).toBeVisible();
  await page.getByRole("button", { name: "Show inference features" }).click();
  await expect(page.getByRole("button", { name: "Hide inference features" })).toBeVisible();
  const open = page.getByRole("button", { name: "Open investigation case" });
  if (await open.isVisible()) await open.click();
  await page.getByLabel("Case status").selectOption("escalated");
  await page.getByLabel("Analyst note").fill("Browser verification note");
  await page.getByRole("button", { name: "Add note" }).click();
  await expect(page.getByText("Browser verification note", { exact: true }).first()).toBeVisible();
  await page.getByLabel("Analyst outcome").selectOption("confirmed_fraud");
  await page.getByRole("button", { name: "Save feedback" }).click();
  await expect(page.getByText("confirmed fraud", { exact: true }).first()).toBeVisible();
  await page.getByRole("link", { name: "Investigation Cases", exact: true }).click();
  await page.getByLabel("Case status filter").selectOption("escalated");
  await expect(page.getByRole("link", { name: id, exact: true })).toBeVisible();
  await page.getByRole("link", { name: "Fraud Alerts", exact: true }).click();
  await expect(page.getByRole("table", { name: "Fraud alerts" })).toBeVisible();
});

test("investigates account profiles, actual wallet graph, and monitoring evidence", async ({ page }) => {
  await signIn(page);
  await page.goto("/accounts");
  await stream(page);
  const { items } = await raw(page, "v1/console/records?stream=" + replay + "&payment_type=crypto_transfer&limit=1");
  const { account_id: account, wallet_id: wallet } = items[0].event;
  await page.getByLabel("Search accounts").fill(account);
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await page.getByRole("link", { name: account, exact: true }).click();
  await expect(page.getByRole("heading", { name: "Behavior comparison" })).toBeVisible();
  await page.getByRole("link", { name: "Crypto Network Explorer", exact: true }).click();
  await page.getByLabel("Wallet ID").fill(wallet);
  await page.getByRole("button", { name: "Find wallet" }).click();
  await expect(page.locator(".react-flow__node").first()).toBeVisible();
  await page.getByLabel("Graph depth").selectOption("2");
  await expect(page.getByRole("heading", { name: "Selected wallet" })).toBeVisible();
  await page.getByRole("button", { name: "Flagged links" }).click();
  await expect(page.getByRole("button", { name: "Flagged links" })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Flagged links" }).click();
  await page.getByRole("button", { name: "Zoom In", exact: false }).click();
  await page.getByRole("link", { name: "Drift Monitoring", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Feature distribution and missingness" })).toBeVisible();
  await expect(page.getByRole("img", { name: "Recent risk score distribution" })).toBeVisible();
  await page.getByLabel("Monitoring domain").selectOption("crypto");
  await expect(page.getByRole("img", { name: "Observed decision precision and recall over time" })).toBeVisible();
});

test("previews threshold costs, denies analyst changes, and records admin revisions", async ({ page }) => {
  await signIn(page);
  await page.goto("/policies");
  await page.getByLabel("Labeled replay stream").selectOption(replay);
  await page.getByRole("button", { name: "Estimate outcomes" }).click();
  await expect(page.getByText("Estimated total cost", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Save risk policy" })).toBeDisabled();
  const denied = await page.request.put("/api/service/v1/policies/payment", { data: { review: .2, block: .9, actor: "e2e" } });
  expect(denied.status()).toBe(403);
  await signIn(page, admin);
  await page.reload();
  const input = page.getByLabel(/Manual review threshold/);
  await input.focus();
  await input.press("ArrowRight");
  await page.getByRole("button", { name: "Save risk policy" }).click();
  await expect(page.getByText("Risk policy saved", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Risk policy version history" })).toBeVisible();
});

test("controls a deterministic backend replay and reconnects the transaction stream", async ({ page }) => {
  await signIn(page);
  await page.goto("/simulator");
  await page.getByRole("button", { name: "Load guided demo" }).click();
  await expect(page.getByLabel("Fraud scenario")).toHaveValue("card_testing");
  await page.getByLabel("Event count").fill("60");
  await page.getByLabel("Events per second").fill("2");
  await page.getByRole("button", { name: "Start replay" }).click();
  await expect(page.getByRole("button", { name: "Pause replay" })).toBeVisible();
  await page.getByRole("button", { name: "Pause replay" }).click();
  await expect(page.getByRole("button", { name: "Resume replay" })).toBeVisible();
  await page.getByLabel("Events per second").fill("4");
  await page.getByRole("button", { name: "Apply speed" }).click();
  await page.getByRole("button", { name: "Resume replay" }).click();
  await expect(page.getByRole("button", { name: "Pause replay" })).toBeVisible();
  await page.getByRole("link", { name: "Watch transactions" }).click();
  await expect(page.getByText("Streaming", { exact: true })).toBeVisible();
  await expect(page.getByRole("table", { name: "Transaction records" })).toBeVisible();
  const paging = page.locator(".pager").getByText(/matching/);
  const firstCount = await paging.textContent();
  await expect(paging).not.toHaveText(firstCount ?? "");
  await page.getByRole("button", { name: "Pause live updates" }).click();
  await expect(page.getByText("Paused", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Resume live updates" }).click();
  await expect(page.getByText("Streaming", { exact: true })).toBeVisible();
  await page.getByRole("link", { name: "Transaction Simulator", exact: true }).click();
  const stop = page.getByRole("button", { name: "Stop replay" });
  await expect(stop).toBeVisible();
  await stop.click();
  await expect.poll(async () => (await raw(page, "v1/simulation")).state).toBe("stopped");
});
