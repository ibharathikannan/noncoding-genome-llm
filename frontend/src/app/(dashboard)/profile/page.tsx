"use client";

import { useState } from "react";
import { Alert, Avatar, Badge, Button, Card, Field, Input, PageHeader, PageLoader, Textarea } from "@/components/ui";
import { errorMessage } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { formatDateTime } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { profileService } from "@/services/profile";

/**
 * Your own profile. Display detail only — nothing here is read by the
 * authorization layer, which goes by your role.
 */
export default function ProfilePage() {
  const { user, refresh } = useAuth();
  const { data, error, loading, reload } = useFetch(["profile"], () => profileService.get());

  if (error) return <Alert>{error.message}</Alert>;
  // `data` is null, not undefined, once the request answers with "no profile yet".
  if (loading && data === undefined) return <PageLoader />;

  return (
    <>
      <PageHeader title="Profile" description="How you appear to other people using this dashboard." />
      <div className="grid gap-6 lg:grid-cols-[1fr_1.3fr]">
        <Card className="p-6">
          <div className="flex items-center gap-4">
            <Avatar name={user?.full_name ?? "?"} size="lg" />
            <div className="min-w-0">
              <p className="truncate font-semibold">{user?.full_name}</p>
              <p className="truncate text-sm text-muted">{user?.email}</p>
            </div>
          </div>
          <dl className="mt-6 space-y-3 text-sm">
            <div className="flex items-center justify-between gap-3">
              <dt className="text-muted">Role</dt>
              <dd>
                <Badge tone="brand">{user?.role}</Badge>
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
              <dt className="text-muted">Research pages</dt>
              <dd>
                {user?.permissions.includes("p8:read") ? (
                  <Badge tone="green">visible</Badge>
                ) : (
                  <Badge tone="amber">no access</Badge>
                )}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
              <dt className="text-muted">Profile saved</dt>
              <dd className="text-muted">{data ? formatDateTime(data.updated_at) : "not yet"}</dd>
            </div>
          </dl>
          <p className="mt-6 border-t border-line pt-4 text-xs leading-relaxed text-muted">
            Your role decides what you can see. To change it, ask an administrator — it is not editable here, and
            nothing on this page affects it.
          </p>
        </Card>

        <ProfileForm
          initial={{
            full_name: data?.full_name ?? user?.full_name ?? "",
            affiliation: data?.affiliation ?? "",
            job_title: data?.job_title ?? "",
            about: data?.about ?? "",
          }}
          onSaved={async () => {
            await refresh(); // the header shows your own name
            reload();
          }}
        />
      </div>
    </>
  );
}

function ProfileForm({
  initial,
  onSaved,
}: {
  initial: { full_name: string; affiliation: string; job_title: string; about: string };
  onSaved: () => Promise<void>;
}) {
  const [fullName, setFullName] = useState(initial.full_name);
  const [affiliation, setAffiliation] = useState(initial.affiliation);
  const [jobTitle, setJobTitle] = useState(initial.job_title);
  const [about, setAbout] = useState(initial.about);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  const [saving, setSaving] = useState(false);

  async function onSubmit(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    setDone(false);
    setSaving(true);
    try {
      await profileService.save({
        full_name: fullName.trim(),
        affiliation: affiliation.trim(),
        job_title: jobTitle.trim(),
        about: about.trim(),
      });
      await onSaved();
      setDone(true);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <Card className="p-6">
      <h2 className="mb-4 text-sm font-semibold">Your details</h2>
      <form onSubmit={onSubmit} className="space-y-4">
        {error && <Alert>{error}</Alert>}
        {done && <Alert tone="success">Profile saved.</Alert>}

        <Field label="Full name" htmlFor="full_name">
          <Input
            id="full_name"
            required
            maxLength={100}
            autoComplete="name"
            value={fullName}
            onChange={(e) => setFullName(e.target.value)}
          />
        </Field>

        <Field label="Affiliation" htmlFor="affiliation" hint="Department, lab or institution. Optional.">
          <Input
            id="affiliation"
            maxLength={200}
            placeholder="NUS-ISS, MTech AI Systems"
            value={affiliation}
            onChange={(e) => setAffiliation(e.target.value)}
          />
        </Field>

        <Field label="Role or title" htmlFor="job_title" hint="Optional.">
          <Input
            id="job_title"
            maxLength={200}
            placeholder="Research student"
            value={jobTitle}
            onChange={(e) => setJobTitle(e.target.value)}
          />
        </Field>

        <Field label="About" htmlFor="about" hint="A few lines on what you work on. Optional.">
          <Textarea
            id="about"
            rows={5}
            maxLength={2000}
            value={about}
            onChange={(e) => setAbout(e.target.value)}
          />
        </Field>

        <div className="pt-1">
          <Button type="submit" loading={saving}>
            Save profile
          </Button>
        </div>
      </form>
    </Card>
  );
}
