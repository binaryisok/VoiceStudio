import { Shell } from "./components/Shell";
import { AppProvider, useApp } from "./lib/app";
import { useRoute } from "./lib/route";
import { ClonePage } from "./pages/Clone";
import { GeneratePage } from "./pages/Generate";
import { JobDetailPage } from "./pages/JobDetail";
import { JobsPage } from "./pages/Jobs";
import { LibraryPage } from "./pages/Library";
import { SettingsPage } from "./pages/Settings";

function Page() {
  const app = useApp();
  const route = useRoute();
  if (app.bootError) {
    return (
      <Shell route={route}>
        <div className="alert bad" role="alert">
          <b>VoiceStudio could not start.</b>
          <br />
          {app.bootError}
        </div>
      </Shell>
    );
  }
  let view;
  if (!app.ready)
    view = (
      <div className="boot" role="status">
        Starting VoiceStudio…
      </div>
    );
  else
    switch (route.page) {
      case "generate":
        view = <GeneratePage route={route} />;
        break;
      case "library":
        view = <LibraryPage />;
        break;
      case "jobs":
        view = <JobsPage />;
        break;
      case "job":
        view = route.id ? <JobDetailPage key={route.id} id={route.id} /> : <JobsPage />;
        break;
      case "settings":
        view = <SettingsPage />;
        break;
      default:
        view = <ClonePage />;
    }
  return <Shell route={route}>{view}</Shell>;
}

export default function App() {
  return (
    <AppProvider>
      <Page />
    </AppProvider>
  );
}
