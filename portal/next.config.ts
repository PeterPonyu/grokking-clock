import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "export",
  basePath: "/grokking-clock",
  images: { unoptimized: true },
  trailingSlash: true,
};

export default nextConfig;
