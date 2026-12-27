import { SciencePlate } from "../../components/SciencePlate";
import { head } from "../../lib/head";
import { loadPlate } from "../../lib/science";

export const metadata = head("/methods/", "Methods · Grokking clock", "Linked sweeps over precision, objective, weight decay and optimizer.");

export default function MethodsPage() {
  return <SciencePlate plate={loadPlate("methods")} />;
}
