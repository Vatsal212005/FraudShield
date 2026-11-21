import { notFound } from "next/navigation";
import Console from "@/components/console";

const views = ["transactions", "alerts", "cases", "accounts", "network", "models", "experiments",
  "features", "monitoring", "policies", "simulator", "health", "settings"];

export default async function Page({ params }: { params: Promise<{ view?: string[] }> }) {
  const { view = [] } = await params;
  if ((view[0] && !views.includes(view[0])) || view.length > 2) notFound();
  return <Console view={view}/>;
}
