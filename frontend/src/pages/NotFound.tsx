import { Link } from "react-router-dom";
import { Compass } from "lucide-react";
import { EmptyState } from "@/components/common/EmptyState";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <div className="flex min-h-[60vh] items-center justify-center">
      <EmptyState
        icon={Compass}
        title="Page not found"
        description="The requested workspace does not exist."
        action={
          <Link to="/">
            <Button variant="metallic" size="sm">
              Return to Command Centre
            </Button>
          </Link>
        }
      />
    </div>
  );
}
