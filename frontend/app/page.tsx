"use client";

import { useState } from "react";
import { Search } from "lucide-react";
import { Input } from "@/components/ui/input";
import { SportFilterChip } from "@/components/sport-filter-chip";
import { TeamCard } from "@/components/team-card";
import { TeamDetailDialog } from "@/components/team-detail-dialog";
import { ChatPanel } from "@/components/chat-panel";
import { SPORTS, PLACEHOLDER_TEAMS, type Sport, type Team } from "@/lib/team-data";

export default function Home() {
  const [query, setQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState<Sport>("all");
  const [selectedTeam, setSelectedTeam] = useState<Team | null>(null);

  const results =
    activeFilter === "all"
      ? PLACEHOLDER_TEAMS
      : PLACEHOLDER_TEAMS.filter((t) => t.sport === activeFilter);

  return (
    <div className="flex min-h-screen flex-col bg-background">
      <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-8 px-6 py-12">
        {/* Hero */}
        <div className="flex flex-col items-center gap-6 text-center">
          <div className="flex flex-col items-center gap-2">
            <h1
              className="text-6xl tracking-wide sm:text-7xl"
              style={{ fontFamily: "var(--font-bebas-neue)" }}
            >
              Sports<span className="text-primary">Team</span>Finder
            </h1>
            <div className="h-1 w-24 rounded-full bg-primary" />
          </div>
          <p className="font-(family-name:--font-kanit) text-lg text-muted-foreground">
            Describe the kind of team you would love.
          </p>

          <div className="relative w-full max-w-xl">
            <Search className="pointer-events-none absolute left-4 top-1/2 h-5 w-5 -translate-y-1/2 text-muted-foreground" />
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Try 'loyal exciting fanbase underdog'"
              className="h-12 rounded-full pl-11 text-base"
            />
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2">
            {SPORTS.map((sport) => (
              <SportFilterChip
                key={sport}
                label={sport}
                active={activeFilter === sport}
                onClick={() => setActiveFilter(sport)}
              />
            ))}
          </div>
        </div>

        <p className="text-center text-sm text-muted-foreground">
          Click any card to see SVD dimension breakdown.
        </p>

        {/* Results */}
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {results.map((team, i) => (
            <TeamCard
              key={team.title}
              team={team}
              rank={i + 1}
              onClick={() => setSelectedTeam(team)}
            />
          ))}
        </div>

        <ChatPanel />
      </div>

      <TeamDetailDialog
        team={selectedTeam}
        onOpenChange={(open) => !open && setSelectedTeam(null)}
      />
    </div>
  );
}
