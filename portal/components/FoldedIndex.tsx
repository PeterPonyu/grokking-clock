"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const TABS = [
  { href: "/", label: "Regimes" },
  { href: "/slopes/", label: "Slopes" },
  { href: "/eos/", label: "EOS" },
  { href: "/scale/", label: "Scale" },
  { href: "/methods/", label: "Methods" },
  { href: "/reproduce/", label: "Reproduce" },
] as const;

function isCurrent(pathname: string, href: string): boolean {
  if (href === "/") {
    return pathname === "/" || pathname === "";
  }
  return pathname === href || pathname === href.replace(/\/$/, "");
}

export function FoldedIndex() {
  const pathname = usePathname() || "/";
  return (
    <nav className="folded-index" aria-label="Folded index">
      {TABS.map((tab) => (
        <Link
          key={tab.href}
          href={tab.href}
          aria-current={isCurrent(pathname, tab.href) ? "page" : undefined}
        >
          {tab.label}
        </Link>
      ))}
    </nav>
  );
}
