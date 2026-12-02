import { api } from "@/lib/api";
import type { Profile } from "@/lib/types";

export interface ProfileInput {
  full_name: string;
  affiliation: string;
  job_title: string;
  about: string;
}

/** The caller's own profile (backend: app/api/routers/profile.py). */
export const profileService = {
  /** The caller's profile, or `null` if they haven't filled one in yet. */
  get: () => api<Profile | null>("/api/profile"),

  /** Creates or replaces the caller's profile, and their display name with it. */
  save: (input: ProfileInput) => api<Profile>("/api/profile", { method: "PUT", body: input }),
};
