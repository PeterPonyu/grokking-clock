import { SciencePlate } from "../../components/SciencePlate";
import { head } from "../../lib/head";
import { loadPlate } from "../../lib/science";

export const metadata = head("/slopes/", "Slopes · Grokking clock", "Grokking delay as a function of weight decay: slopes across studies, balanced fit, censoring and uncertainty.");

export default function SlopesPage() {
  return <SciencePlate plate={loadPlate("slopes")} />;
}
