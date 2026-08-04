import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import type { Team } from "@/lib/team-data";

export function TeamDetailDialog({
  team,
  onOpenChange,
}: {
  team: Team | null;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog open={!!team} onOpenChange={onOpenChange}>
      <DialogContent showCloseButton={false} className="max-h-[85vh] max-w-2xl overflow-y-auto p-0">
        {team && (
          <div className="flex flex-col gap-5 p-6">
            <div className="flex items-start justify-between">
              <div className="flex flex-col gap-1">
                <span className="text-xs font-semibold uppercase tracking-widest text-muted-foreground">
                  {team.sport} · MATCH
                </span>
                <DialogHeader className="p-0 text-left">
                  <DialogTitle
                    className="text-4xl tracking-wide"
                    style={{ fontFamily: "var(--font-bebas-neue)" }}
                  >
                    {team.title}
                  </DialogTitle>
                </DialogHeader>
                <p className="text-sm text-muted-foreground">{team.league}</p>
              </div>
              <Button
                variant="ghost"
                size="icon"
                onClick={() => onOpenChange(false)}
                aria-label="Close"
              >
                <X className="h-4 w-4" />
              </Button>
            </div>

            <Separator />

            <div className="grid grid-cols-3 gap-4 text-center">
              <div className="flex flex-col gap-1">
                <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  Overall Score
                </span>
                <span className="text-xl font-semibold">{team.overall}</span>
              </div>
              <div className="flex flex-col gap-1">
                <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  Cosine Similarity
                </span>
                <span className="text-xl font-semibold">{team.cosine}</span>
              </div>
              <div className="flex flex-col gap-1">
                <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  Lexical
                </span>
                <span className="text-xl font-semibold">{team.lexical}</span>
              </div>
            </div>
            <p className="text-center text-xs text-muted-foreground">
              Overall combines semantic cosine, lexical overlap, and ranking signals.
            </p>

            <Separator />

            <div className="flex flex-col gap-2">
              <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                Top Latent Dimensions
              </h4>
              <div className="flex flex-wrap gap-2">
                {team.topDims.map((dim) => (
                  <Badge key={dim} variant="secondary">
                    {dim}
                  </Badge>
                ))}
              </div>
            </div>

            <Separator />

            <div className="flex flex-col gap-2">
              <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                Dimension Breakdown
              </h4>
              <Accordion defaultValue={["dim-0"]}>
                {team.dims.map((dim, idx) => (
                  <AccordionItem key={dim.label} value={`dim-${idx}`}>
                    <AccordionTrigger>
                      <span className="flex w-full items-center justify-between pr-2">
                        <span>{dim.label}</span>
                        <span className="text-sm text-muted-foreground">
                          {dim.contribution >= 0 ? "+" : ""}
                          {dim.contribution.toFixed(3)}
                        </span>
                      </span>
                    </AccordionTrigger>
                    <AccordionContent>
                      <div className="flex flex-col gap-3">
                        <p className="text-sm text-muted-foreground">{dim.blurb}</p>
                        <div className="flex flex-col gap-2">
                          {dim.terms.map((t) => (
                            <div key={t.term} className="flex items-center gap-3 text-xs">
                              <span className="w-20 shrink-0 truncate">{t.term}</span>
                              <div className="h-1.5 flex-1 rounded-full bg-muted">
                                <div
                                  className="h-1.5 rounded-full bg-primary"
                                  style={{
                                    width: `${Math.min(100, Math.abs(t.weight) * 150)}%`,
                                  }}
                                />
                              </div>
                              <span className="w-12 shrink-0 text-right">
                                {t.weight >= 0 ? "+" : ""}
                                {t.weight.toFixed(3)}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </AccordionContent>
                  </AccordionItem>
                ))}
              </Accordion>
            </div>

            <Separator />

            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col gap-2">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  Exact query term hits
                </h4>
                <div className="flex flex-wrap gap-1.5">
                  {team.exactHits.map((term) => (
                    <Badge key={term}>{term}</Badge>
                  ))}
                </div>
              </div>
              <div className="flex flex-col gap-2">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  Query expansions (via embeddings)
                </h4>
                <div className="flex flex-wrap gap-1.5">
                  {team.expansions.map((term) => (
                    <Badge key={term} variant="outline">
                      {term}
                    </Badge>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
