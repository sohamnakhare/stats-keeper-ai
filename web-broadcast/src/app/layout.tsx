import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "StatsKeeper Live Broadcast",
  description: "Sub-second live game broadcast with synced score bug",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
