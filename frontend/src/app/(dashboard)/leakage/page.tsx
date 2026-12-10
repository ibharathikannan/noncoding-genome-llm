"use client";

import { LeakageDemo } from "@/components/findings/LeakageDemo";
import { RequirePermission } from "@/components/RequirePermission";
import { PageHeader } from "@/components/ui";

export default function LeakagePage() {
  return (
    <RequirePermission permission="p8:read">
      <PageHeader
        eyebrow="Benchmark integrity"
        title="Is this sequence already in the training set?"
        description="The central finding of the project, made checkable. Paste a sequence and the page looks it up against the iEnhancer-2L training splits, then shows the composition features that a one-parameter model uses to match published deep architectures on the same benchmark."
      />
      <LeakageDemo />
    </RequirePermission>
  );
}
