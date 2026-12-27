import { RegimePlane } from "../components/RegimePlane";
import { head } from "../lib/head";
import { loadAtlasPlates } from "../lib/science";

export const metadata = head(
  "/",
  "Training factors and the grokking delay · Grokking clock",
  "Dependence of the delay between memorization and generalization on precision, objective, weight decay and optimizer.",
);

export default function RegimesPage() {
  return <RegimePlane plates={loadAtlasPlates()} />;
}
