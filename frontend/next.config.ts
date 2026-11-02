import type { NextConfig } from "next";
const config: NextConfig = {
  devIndicators: false,
  poweredByHeader: false,
  output: "standalone",
  experimental: { cpus: 1 },
  turbopack: { root: process.cwd() },
};
export default config;
