/**
 * The project's full title, as it appears on the brief. APP_NAME_SHORT is for
 * places with no room for it -- the sidebar lockup, the browser tab -- and is
 * never a different name, only a shortening of the same one.
 */
export const APP_NAME =
  process.env.NEXT_PUBLIC_APP_NAME ??
  "Interpretation of non-coding genome using deep learning and large language model (LLM)";

export const APP_NAME_SHORT =
  process.env.NEXT_PUBLIC_APP_NAME_SHORT ?? "Non-coding genome LLM";
