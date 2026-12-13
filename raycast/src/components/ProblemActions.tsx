import { Action, ActionPanel, Icon, openExtensionPreferences } from "@raycast/api";

import { START_COMMAND } from "../lib/raycast";

/** Actions for an empty view that shows a server problem. */
export function ProblemActions(props: { onRetry?: () => void; children?: React.ReactNode }) {
  return (
    <ActionPanel>
      {props.children}
      {props.onRetry ? <Action title="Try Again" icon={Icon.ArrowClockwise} onAction={props.onRetry} /> : null}
      <Action.CopyToClipboard title="Copy Start Command" content={START_COMMAND} />
      <Action title="Open Extension Preferences" icon={Icon.Gear} onAction={openExtensionPreferences} />
    </ActionPanel>
  );
}
