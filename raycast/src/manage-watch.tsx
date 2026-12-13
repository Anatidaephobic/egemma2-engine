import {
  Action,
  ActionPanel,
  Alert,
  confirmAlert,
  Form,
  Icon,
  List,
  showToast,
  Toast,
  useNavigation,
} from "@raycast/api";
import { usePromise } from "@raycast/utils";
import { homedir } from "node:os";
import { useEffect, useMemo, useState } from "react";

import { ProblemActions } from "./components/ProblemActions";
import type { WatchConfig, WatchConfigResponse, WatchRule } from "./lib/api";
import { shortenPath } from "./lib/format";
import { FormValues, formToConfig, valuesFrom } from "./lib/watch-form";
import { describeError, getClient } from "./lib/raycast";

const HOME = homedir();

function ruleNotes(rules: WatchRule[]): string {
  const off = rules.filter((r) => r.status !== "applies");
  if (!off.length) return "";
  return off
    .map(
      (r) =>
        `${r.flag === "allow" ? "Allow" : "Deny"} ${shortenPath(r.path, HOME)}: ${
          r.status === "missing" ? "that path isn't there" : "it's outside the watched folders, so it does nothing"
        }`,
    )
    .join("\n");
}

export default function ManageWatch(props: { onSaved?: () => void }) {
  const client = useMemo(() => {
    try {
      return getClient();
    } catch {
      return null;
    }
  }, []);
  const { data, isLoading, error, revalidate } = usePromise(async () => (client ?? getClient()).watchConfig(), []);

  const problem = error ? describeError(error) : null;
  if (problem || !client) {
    return (
      <List isLoading={isLoading}>
        <List.EmptyView
          icon={problem?.kind === "offline" ? Icon.Plug : Icon.Warning}
          title={problem?.title ?? "Loading…"}
          description={problem?.description}
          actions={<ProblemActions onRetry={revalidate} />}
        />
      </List>
    );
  }
  if (!data) return <Form isLoading />;
  return <WatchForm initial={data} onSaved={props.onSaved} reload={revalidate} />;
}

function WatchForm(props: { initial: WatchConfigResponse; onSaved?: () => void; reload: () => void }) {
  const { pop } = useNavigation();
  const [current, setCurrent] = useState(props.initial);
  const [folderError, setFolderError] = useState<string | undefined>();
  const config = current.config;

  const [values, setValues] = useState<FormValues>(() => valuesFrom(config));
  useEffect(() => setValues(valuesFrom(current.config)), [current]);

  function set<K extends keyof FormValues>(key: K) {
    return (value: FormValues[K]) => setValues((v) => ({ ...v, [key]: value }));
  }

  async function save() {
    let body: WatchConfig;
    try {
      body = formToConfig(values);
    } catch (error) {
      if (!values.folders.length) setFolderError("Pick at least one folder");
      await showToast({ style: Toast.Style.Failure, title: "Check the settings", message: (error as Error).message });
      return;
    }
    const toast = await showToast({ style: Toast.Style.Animated, title: "Saving Watch settings…" });
    try {
      const saved = await getClient().saveWatchConfig(body);
      setCurrent(saved);
      const notes = ruleNotes(saved.rules);
      toast.style = Toast.Style.Success;
      toast.title = "Watch settings saved";
      toast.message = notes || "The next run uses them, scheduled or from Raycast.";
      props.onSaved?.();
      if (!notes) pop();
    } catch (error) {
      toast.style = Toast.Style.Failure;
      toast.title = "Couldn't save";
      toast.message = describeError(error).description;
    }
  }

  async function reset() {
    const confirmed = await confirmAlert({
      title: "Go back to the default Watch settings?",
      message: "This removes the saved folders and rules. Watch goes back to your Documents folder.",
      primaryAction: { title: "Reset", style: Alert.ActionStyle.Destructive },
    });
    if (!confirmed) return;
    try {
      await getClient().resetWatchConfig();
      setCurrent(await getClient().watchConfig());
      props.onSaved?.();
      await showToast({ style: Toast.Style.Success, title: "Watch settings reset" });
    } catch (error) {
      await showToast({
        style: Toast.Style.Failure,
        title: "Couldn't reset",
        message: describeError(error).description,
      });
    }
  }

  const notes = ruleNotes(current.rules);
  return (
    <Form
      navigationTitle="Manage Watch"
      actions={
        <ActionPanel>
          <Action.SubmitForm title="Save Settings" icon={Icon.Check} onSubmit={save} />
          <Action title="Reload Saved Settings" icon={Icon.ArrowClockwise} onAction={props.reload} />
          <Action title="Reset to Defaults" icon={Icon.Trash} style={Action.Style.Destructive} onAction={reset} />
        </ActionPanel>
      }
    >
      <Form.Description
        text={
          current.saved
            ? `Saved in ${shortenPath(current.path, HOME)}. The scheduled job and the command line read the same file.`
            : "Nothing saved yet, so Watch uses the defaults below."
        }
      />
      <Form.FilePicker
        id="folders"
        title="Folders"
        info="Watch indexes everything under these folders."
        canChooseDirectories
        canChooseFiles={false}
        allowMultipleSelection
        value={values.folders}
        error={folderError}
        onChange={(v) => {
          setFolderError(undefined);
          set("folders")(v);
        }}
      />
      <Form.TextArea
        id="allow"
        title="Allow"
        info="One full path per line. These are indexed even where a built-in rule would skip them. The most specific rule wins; a tie goes to Deny."
        placeholder={`${HOME}/Documents/.notes`}
        value={values.allow}
        onChange={set("allow")}
      />
      <Form.TextArea
        id="deny"
        title="Deny"
        info="One full path per line. Watch never indexes these."
        placeholder={`${HOME}/Documents/Private`}
        value={values.deny}
        onChange={set("deny")}
      />
      {notes ? <Form.Description title="Rule notes" text={notes} /> : null}
      <Form.Separator />
      <Form.Checkbox
        id="includeSystem"
        title="Also index"
        label="System folders"
        info="Folders Watch normally skips, like caches and Library."
        value={values.includeSystem}
        onChange={set("includeSystem")}
      />
      <Form.Checkbox
        id="includeApps"
        label="App bundles and program folders"
        value={values.includeApps}
        onChange={set("includeApps")}
      />
      <Form.Dropdown id="scope" title="Scope" value={values.scope} onChange={set("scope")}>
        <Form.Dropdown.Item value="personal" title="Personal files" />
        <Form.Dropdown.Item value="code" title="Code" />
      </Form.Dropdown>
      <Form.TextField
        id="maxMinutes"
        title="Time cap (minutes)"
        info="How long one run may take. 0 means no cap; the next run carries on where this one stopped."
        placeholder="5"
        value={values.maxMinutes}
        onChange={set("maxMinutes")}
      />
      <Form.Checkbox
        id="onBattery"
        title="Battery"
        label="Run on battery power"
        value={values.onBattery}
        onChange={set("onBattery")}
      />
    </Form>
  );
}
