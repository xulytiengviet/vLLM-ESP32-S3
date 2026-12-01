if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/student_weights.h")
    message(FATAL_ERROR "Run tools/export_weights.py with your authorized Student artifact, or --fixture for CI only")
endif()
idf_component_register(SRCS "main.cpp" "nano.cpp" "../../firmware/main/web/wifi_ap.cpp"
    INCLUDE_DIRS "." "../../firmware/main/web"
    REQUIRES esp_wifi esp_event esp_netif nvs_flash esp_http_server esp_timer heap json freertos esp_system)
