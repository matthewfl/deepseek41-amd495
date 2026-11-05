#include "../runtime/src/deepseek4/selected_id_capture_plan.h"
#include <cassert>
int main() {
 using luce::deepseek4::selected_id_capture_plan;
 using luce::deepseek4::selected_id_capture_window_end;
 assert(selected_id_capture_window_end(131072,131071)==131071);
 assert(selected_id_capture_window_end(65536,131071)==65536);
 auto actual=selected_id_capture_plan(129024,2047,131071);
 assert(actual.first==1535 && actual.rows==512);
 assert(!selected_id_capture_plan(129024,2047,131072).rows);
 { luce::deepseek4::SelectedIdCaptureEndpointScope scope(131071);
   assert(luce::deepseek4::selected_id_capture_query_endpoint==131071); }
 assert(luce::deepseek4::selected_id_capture_query_endpoint==0);
 auto p=selected_id_capture_plan(57344,8192,65536);
 assert(p.first==7680 && p.rows==512 && p.bytes==1048576);
 p=selected_id_capture_plan(122880,8192,131072);
 assert(p.first==7680 && p.rows==512);
 assert(!selected_id_capture_plan(65025,1024,65536).rows);
 assert(!selected_id_capture_plan(0,8192,65536).rows);
 assert(!selected_id_capture_plan(65536,8192,65536).rows);
 assert(!selected_id_capture_plan(-1,8192,65536).rows);
 assert(!selected_id_capture_plan(65024,511,65536).rows);
 p=selected_id_capture_plan(65024,512,65536);
 assert(p.first==0 && p.rows==512);
}
