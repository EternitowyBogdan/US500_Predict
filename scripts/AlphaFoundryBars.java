// Optional local JForex DEMO adapter. No subscriptions, account queries or orders.
// Only the two public, closed M1 bars of the selected instrument leave the callback.
import com.dukascopy.api.IAccount;
import com.dukascopy.api.IBar;
import com.dukascopy.api.IContext;
import com.dukascopy.api.IMessage;
import com.dukascopy.api.IStrategy;
import com.dukascopy.api.ITick;
import com.dukascopy.api.Instrument;
import com.dukascopy.api.JFException;
import com.dukascopy.api.Period;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.time.ZoneOffset;

public final class AlphaFoundryBars implements IStrategy {
    private static final String HEADER =
        "utc_ms,received_ms,b_open,b_high,b_low,b_close,b_volume,a_open,a_high,a_low,a_close,a_volume\n";
    private File directory;

    private static boolean selected(Instrument instrument) {
        return instrument != null && "USA500IDXUSD".equals(instrument.name());
    }

    @Override public void onStart(IContext context) throws JFException {
        boolean found = false;
        for (Instrument instrument : context.getSubscribedInstruments()) found |= selected(instrument);
        if (!found) {
            throw new JFException("Select USA500.IDX/USD in the DEMO feed first.");
        }
        directory = context.getFilesDir();
        if (directory == null || !directory.isDirectory()) {
            throw new JFException("JForex files directory unavailable.");
        }
    }

    private static String quote(IBar bar) {
        return "," + bar.getOpen() + "," + bar.getHigh() + "," + bar.getLow()
            + "," + bar.getClose() + "," + bar.getVolume();
    }

    @Override public synchronized void onBar(Instrument instrument, Period interval,
                                              IBar askBar, IBar bidBar) throws JFException {
        if (!selected(instrument) || !Period.ONE_MIN.equals(interval)) return;
        long start = bidBar.getTime();
        long received = System.currentTimeMillis();
        if (start != askBar.getTime() || start % 60000L != 0L || received < start + 60000L) {
            throw new JFException("M1 clock mismatch.");
        }
        if (!(askBar.getVolume() > 0) || !(bidBar.getVolume() > 0)) return;
        String day = Instant.ofEpochMilli(start).atZone(ZoneOffset.UTC).toLocalDate().toString();
        File file = new File(directory, "AF_USA500IDXUSD_" + day + ".csv");
        String text = (file.length() == 0 ? HEADER : "")
            + start + "," + received + quote(bidBar) + quote(askBar) + "\n";
        try (FileOutputStream stream = new FileOutputStream(file, true)) {
            stream.write(text.getBytes(StandardCharsets.US_ASCII));
        } catch (IOException error) {
            throw new JFException("Cannot save closed M1 pair.");
        }
    }

    @Override public void onTick(Instrument instrument, ITick tick) {}
    @Override public void onMessage(IMessage message) {}
    @Override public void onAccount(IAccount account) {}
    @Override public void onStop() {}
}
