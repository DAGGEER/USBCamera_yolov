package com.agenew.libyolov5;

import android.content.Context;

public class NativeEntry {
    //加载 C++ 层的动态库 .so 文件。名字要和你用 CMakeLists.txt 构建出的库名一致。
    static {
        System.loadLibrary("mtknp7");
    }

    //声明一个 native 函数，对应 C++ 层的 Java_com_agenew_libyolov5_NativeEntry_setConfig。参数是 JSON 字符串。
    public static native void setConfig(String json);

    //读取 assets 下的 config.json 文件，并调用 setConfig(json)，将配置字符串传递给 native 层。
    public static void init(Context context) {
        String json = ConfigManager.loadConfig(context, "config.json");
        setConfig(json);
    }
}
