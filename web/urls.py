from django.urls import path, re_path
from . import views, views_plants, knowledge_views, agent_views
from .auth_views import (
    deepmass_login,
    deepmass_logout,
    deepmass_required
)


urlpatterns = [
    path('compound/list/', views.compound_list, name='compound_list'),
    path('compound/<int:pk>/', views.compound_detail, name='compound_detail'),
    path("compounds/api/", views.compound_list_api, name="compound_list_api"),


    path('plants/', views_plants.plant_list, name='plant_list'),
    path("plants/api/", views_plants.plant_list_api, name="plant_list_api"),
    path('plant/<str:latin_name>/', views_plants.plant_detail, name='plant_detail'),
    path("api/plant/<str:latin_name>/", views_plants.plant_detail_api),

    path('', views.home, name='home'),
    path('search/', deepmass_required(views.search), name='search'),
    path('knowledge/', deepmass_required(knowledge_views.knowledge_search), name='knowledge_search'),
    path('expert-qa/',
        deepmass_required(agent_views.expert_qa),
        name='expert_qa'),

    path('expert-qa/api/health',
        deepmass_required(agent_views.agent_health, api=True),
        name='expert_qa_health'),

    path('expert-qa/api/models',
        deepmass_required(agent_views.agent_models, api=True),
        name='expert_qa_models'),

    path('expert-qa/api/chat/stream',
        deepmass_required(agent_views.agent_chat_stream, api=True),
        name='expert_qa_chat_stream'),

    path('expert-qa/api/chat/<str:request_id>/cancel',
        deepmass_required(agent_views.agent_chat_cancel, api=True),
        name='expert_qa_chat_cancel'),

    re_path(r"^plant/(?P<latin_name>[^/]+)/(?P<compound_id>[^/]+)/$",
            views_plants.plant_compound_detail, name="plant_compound_detail"),

    path("similar/<int:compound_id>/<int:spectrum_idx>/",
         views.similar_compare, name="similar_compare"),

    # Structure Query
    path("structure-query/",
        deepmass_required(views.structure_query),
        name="structure_query"),

    path("structure-query/result/",
        deepmass_required(views.structure_search),
        name="structure_result"),

    path('molecular_weight_query/',
        deepmass_required(views.molecular_weight_query),
        name='molecular_weight_query'),

    path('molecular_weight_search/',
        deepmass_required(views.molecular_weight_search),
        name='molecular_weight_search'),

    path("mw/api/",
        deepmass_required(views.mw_api, api=True),
        name="mw_api"),

    path('msms_search/',
        deepmass_required(views.msms_search),
        name='msms_search'),

    path('msms_result/',
        deepmass_required(views.msms_result),
        name='msms_result'),

    # ================= 登录与退出 =================
    path("login/", deepmass_login, name="deepmass_login"),
    path("logout/", deepmass_logout, name="deepmass_logout"),

]
