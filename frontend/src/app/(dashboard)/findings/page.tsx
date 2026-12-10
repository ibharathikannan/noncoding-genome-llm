"use client";

import { FindingsReport } from "@/components/findings/FindingsReport";
import { RequirePermission } from "@/components/RequirePermission";

export default function FindingsPage() {
  return (
    <RequirePermission permission="p8:read">
      <FindingsReport />
    </RequirePermission>
  );
}
