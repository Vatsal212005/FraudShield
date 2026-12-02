import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  fullyParallel: false,
  timeout: 65000,
  use: {
    baseURL: process.env.FRAUDSHIELD_E2E_URL ?? "http://127.0.0.1:3000",
    channel: "chrome",
    viewport: { width: 1440, height: 1040 },
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  reporter: "list",
});
