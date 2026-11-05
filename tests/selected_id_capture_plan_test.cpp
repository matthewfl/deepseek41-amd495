#include "../runtime/src/deepseek4/selected_id_capture_plan.h"
#include <cassert>
int main() {
 using luce::deepseek4::selected_id_capture_plan;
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
