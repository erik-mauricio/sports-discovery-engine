import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardFooter, CardHeader } from "@/components/ui/card";
import type { Team } from "@/lib/team-data";

export function TeamCard({
  team,
  rank,
  onClick,
}: {
  team: Team;
  rank: number;
  onClick: () => void;
}) {
  return (
    <Card
      onClick={onClick}
      className="cursor-pointer gap-4 py-5 transition-colors hover:border-primary"
    >
      <CardHeader className="flex flex-row items-center justify-between px-5">
        <span className="text-xs font-semibold tracking-widest text-muted-foreground">
          RANK: {String(rank).padStart(2, "0")}
        </span>
        <Badge variant="secondary" className="capitalize">
          {team.sport}
        </Badge>
      </CardHeader>
      <CardContent className="flex flex-col gap-2 px-5">
        <h3
          className="text-2xl tracking-wide"
          style={{ fontFamily: "var(--font-bebas-neue)" }}
        >
          {team.title}
        </h3>
        <p className="text-sm font-medium text-muted-foreground">{team.league}</p>
        <p className="text-sm leading-relaxed">{team.summary}</p>
        {team.topDims.length > 0 && (
          <div className="mt-1 flex flex-col gap-2">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Top Latent Dimensions
            </h4>
            <div className="flex flex-wrap gap-1.5">
              {team.topDims.map((dim) => (
                <Badge key={dim} variant="outline" className="font-normal">
                  {dim}
                </Badge>
              ))}
            </div>
          </div>
        )}
      </CardContent>
      <CardFooter className="grid grid-cols-3 gap-2 border-t px-5 pt-4 text-xs">
        <div className="flex flex-col gap-0.5">
          <span className="text-muted-foreground">overall</span>
          <strong>{team.overall}</strong>
        </div>
        <div className="flex flex-col gap-0.5">
          <span className="text-muted-foreground">cosine</span>
          <strong>{team.cosine}</strong>
        </div>
        <div className="flex flex-col gap-0.5">
          <span className="text-muted-foreground">lexical</span>
          <strong>{team.lexical}</strong>
        </div>
      </CardFooter>
    </Card>
  );
}
