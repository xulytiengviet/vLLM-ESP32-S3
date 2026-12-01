#include "nano.h"
#include "ui.h"
#include "wifi_ap.h"
#include "esp_http_server.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "cJSON.h"
#include <cstdio>
#include <cmath>
#include <cstring>
#include "sdkconfig.h"
#if defined(CONFIG_SPIRAM) && CONFIG_SPIRAM
#error PSRAM must be disabled
#endif
static constexpr uint32_t CAP=MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT;
static constexpr size_t RESERVE=32*1024;
static float logits[Nano::V];
static esp_err_t fail(httpd_req_t* req,const char* code,const char* msg){
    httpd_resp_set_status(req,code);httpd_resp_set_type(req,"application/json");return httpd_resp_sendstr(req,msg);
}
static esp_err_t index(httpd_req_t* req){
    httpd_resp_set_type(req,"text/html; charset=utf-8");httpd_resp_set_hdr(req,"Cache-Control","no-store");return httpd_resp_send(req,PAGE,strlen(PAGE));
}
static esp_err_t status(httpd_req_t* req){
    char s[512];snprintf(s,sizeof(s),"{\"fixture\":%s,\"params\":396960,\"context\":256,\"workspace_bytes\":%u,\"free_internal\":%u,\"min_free_internal\":%u,\"largest_internal\":%u,\"psram_heap\":%u,\"model_sha256\":\"%s\"}",Nano::fixture()?"true":"false",(unsigned)Nano::workspace_bytes(),(unsigned)heap_caps_get_free_size(CAP),(unsigned)heap_caps_get_minimum_free_size(CAP),(unsigned)heap_caps_get_largest_free_block(CAP),(unsigned)heap_caps_get_total_size(MALLOC_CAP_SPIRAM),Nano::model_sha());
    httpd_resp_set_type(req,"application/json");return httpd_resp_sendstr(req,s);
}
static esp_err_t chat(httpd_req_t* req){
    // Single HTTP server task owns model workspace; no serial inference race.
    if(Nano::fixture())return fail(req,"503 Service Unavailable","{\"error\":\"CI fixture; export authorized trained weights\"}");
    if(heap_caps_get_free_size(CAP)<RESERVE)return fail(req,"503 Service Unavailable","{\"error\":\"low internal SRAM\"}");
    char body[1200];size_t len=req->content_len;if(!len||len>=sizeof(body))return fail(req,"413 Payload Too Large","{\"error\":\"request too long\"}");
    size_t off=0;while(off<len){int n=httpd_req_recv(req,body+off,len-off);if(n<=0)return fail(req,"400 Bad Request","{\"error\":\"read failed\"}");off+=n;}body[len]=0;
    if(memchr(body,0,len))return fail(req,"400 Bad Request","{\"error\":\"embedded NUL\"}");
    cJSON* j=cJSON_ParseWithOpts(body,nullptr,true);if(!j||!cJSON_IsArray(j)){cJSON_Delete(j);return fail(req,"400 Bad Request","{\"error\":\"expected token ID array\"}");}
    uint16_t ids[223];int count=cJSON_GetArraySize(j);bool ok=count>0&&count<=223;int i=0;cJSON* item=nullptr;
    if(ok){cJSON_ArrayForEach(item,j){double n=item->valuedouble;if(!cJSON_IsNumber(item)||!std::isfinite(n)||n<0||n>282||std::floor(n)!=n){ok=false;break;}ids[i++]=(uint16_t)n;}}
    cJSON_Delete(j);if(!ok)return fail(req,"400 Bad Request","{\"error\":\"invalid token IDs\"}");
    Nano::reset();int64_t start=esp_timer_get_time();
    if(!Nano::forward(Nano::BOS,logits))return fail(req,"500 Internal Server Error","{\"error\":\"forward failed\"}");
    for(i=0;i<count;i++){if(!Nano::forward(ids[i],logits))return fail(req,"500 Internal Server Error","{\"error\":\"forward failed\"}");vTaskDelay(1);}
    int64_t pre=esp_timer_get_time(),first=0,last=pre;int generated=0;char reply[700];int offset=snprintf(reply,sizeof(reply),"{\"ids\":[");
    for(i=0;i<32;i++){
        int best=0;for(int k=1;k<Nano::V;k++)if(k!=Nano::BOS&&k!=Nano::PAD&&logits[k]>logits[best])best=k;
        if(best==Nano::EOS)break;
        int64_t now=esp_timer_get_time();if(!generated)first=now;last=now;
        offset+=snprintf(reply+offset,sizeof(reply)-offset,"%s%d",generated?",":"",best);generated++;
        if(i==31)break;
        if(!Nano::forward(best,logits))return fail(req,"500 Internal Server Error","{\"error\":\"forward failed\"}");
        vTaskDelay(1);
    }
    int64_t end=esp_timer_get_time();double rate=(generated>1&&last>first)?(generated-1)*1e6/double(last-first):0.0;
    snprintf(reply+offset,sizeof(reply)-offset,"],\"generated\":%d,\"prefill_ms\":%.3f,\"ttft_ms\":%.3f,\"decode_tok_s\":%.3f,\"e2e_ms\":%.3f,\"free_internal\":%u,\"min_free_internal\":%u}",generated,(pre-start)/1000.0,generated?(first-start)/1000.0:-1.0,rate,(end-start)/1000.0,(unsigned)heap_caps_get_free_size(CAP),(unsigned)heap_caps_get_minimum_free_size(CAP));
    httpd_resp_set_type(req,"application/json");httpd_resp_set_hdr(req,"Cache-Control","no-store");return httpd_resp_sendstr(req,reply);
}
extern "C" void app_main(){
    if(heap_caps_get_total_size(MALLOC_CAP_SPIRAM)!=0){ESP_LOGE("NANO","PSRAM active; refused");return;}
    // Random WPA2 password per boot, USB serial only. Existing WiFi helper logs credentials.
    char password[17];snprintf(password,sizeof(password),"%08lx%08lx",(unsigned long)esp_random(),(unsigned long)esp_random());
    ESP_ERROR_CHECK(Web::WifiAP::init("Student-Nano",password));
    if(heap_caps_get_free_size(CAP)<RESERVE){ESP_LOGE("NANO","Not enough internal heap after WiFi");return;}
    httpd_config_t cfg=HTTPD_DEFAULT_CONFIG();cfg.stack_size=8192;cfg.max_open_sockets=3;cfg.lru_purge_enable=true;cfg.recv_wait_timeout=5;cfg.send_wait_timeout=5;
    httpd_handle_t server=nullptr;ESP_ERROR_CHECK(httpd_start(&server,&cfg));
    httpd_uri_t a{};a.uri="/";a.method=HTTP_GET;a.handler=index;ESP_ERROR_CHECK(httpd_register_uri_handler(server,&a));
    a.uri="/api/status";a.handler=status;ESP_ERROR_CHECK(httpd_register_uri_handler(server,&a));
    a.uri="/api/chat";a.method=HTTP_POST;a.handler=chat;ESP_ERROR_CHECK(httpd_register_uri_handler(server,&a));
    ESP_LOGI("NANO","Workspace %u B; internal free %u B; fixture=%d",(unsigned)Nano::workspace_bytes(),(unsigned)heap_caps_get_free_size(CAP),Nano::fixture());
}
