package com.agenew.libyolov5;

import android.content.Context;
import java.io.*;

public class ConfigManager {
    public static String loadConfig(Context context, String fileName) {
        StringBuilder builder = new StringBuilder();
        try {
            InputStream is = context.getAssets().open(fileName);
            BufferedReader reader = new BufferedReader(new InputStreamReader(is));
            String line;
            while ((line = reader.readLine()) != null) {
                builder.append(line);
            }
            reader.close();
            is.close();
        } catch (IOException e) {
            e.printStackTrace();
        }
        return builder.toString();
    }
}
