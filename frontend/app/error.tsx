"use client";
import { Button } from "@/components/ui/button";
export default function ErrorBoundary({ reset }: { error: Error; reset: () => void }) {
  return <main className="content"><h1>Workspace error</h1><p>This view could not load.</p><Button onClick={reset}>Try again</Button></main>;
}
