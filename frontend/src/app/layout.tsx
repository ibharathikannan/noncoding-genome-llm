import type { Metadata } from "next";
import "./globals.css";
import { LoadingOverlay } from "@/components/LoadingOverlay";
import { AuthProvider } from "@/lib/auth";
import { APP_NAME, APP_NAME_SHORT } from "@/lib/config";

export const metadata: Metadata = {
  title: { default: APP_NAME, template: `%s · ${APP_NAME_SHORT}` },
  description:
    `Pretraining runs, scaling decisions and reference results for ${APP_NAME} — a PyTorch re-implementation of the LOGO DNA language model at reduced scale.`,
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full">
        <LoadingOverlay />
        <AuthProvider>{children}</AuthProvider>
      </body>
    </html>
  );
}
